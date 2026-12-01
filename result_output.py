import argparse
import csv
import glob
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from segment_anything import sam_model_registry

join = os.path.join


class MedSAM(nn.Module):

    def __init__(self, image_encoder, mask_decoder, prompt_encoder, fat_net):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        self.fat_net = fat_net
        for param in self.image_encoder.parameters():
            param.requires_grad = False
        for param in self.mask_decoder.parameters():
            param.requires_grad = False
        for param in self.prompt_encoder.parameters():
            param.requires_grad = False
        for name, param in self.mask_decoder.named_parameters():
            if 'attention_fusion' in name:
                param.requires_grad = True
            if 'output_upscaling' in name:
                param.requires_grad = True
        for param in self.fat_net.parameters():
            param.requires_grad = True

    def forward(self, image, box):
        image_embedding_sam = self.image_encoder(image)
        fused_embedding, cnn_features = self.fat_net(image_embedding_sam, image)
        with torch.no_grad():
            box_torch = torch.as_tensor(box, dtype=torch.float32, device=image.device)
            if len(box_torch.shape) == 2:
                box_torch = box_torch[:, None, :]
            sparse_embeddings, dense_embeddings = self.prompt_encoder(points=None, boxes=box_torch, masks=None)
        low_res_masks, _ = self.mask_decoder(image_embeddings=fused_embedding, image_pe=self.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse_embeddings, dense_prompt_embeddings=dense_embeddings, cnn_features=cnn_features, multimask_output=False)
        ori_res_masks = F.interpolate(low_res_masks, size=(image.shape[2], image.shape[3]), mode='bilinear', align_corners=False)
        return ori_res_masks


class AttentionFAM(nn.Module):

    def __init__(self, initial_bias=0.8):
        super(AttentionFAM, self).__init__()
        self.attention_conv = nn.Conv2d(in_channels=512, out_channels=256, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        if not 0.0 < initial_bias < 1.0:
            raise ValueError('initial_bias must lie strictly between 0 and 1')
        self.beta = nn.Parameter(torch.logit(torch.tensor(initial_bias, dtype=torch.float32)))

    @property
    def bias_factor(self):
        return torch.sigmoid(self.beta)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        legacy_key, beta_key = (prefix + 'bias_factor', prefix + 'beta')
        if legacy_key in state_dict:
            legacy_bias = state_dict.pop(legacy_key)
            if beta_key in state_dict:
                error_msgs.append(f'Both {legacy_key} and {beta_key} are present')
            elif legacy_bias.numel() != 1 or not bool(torch.isfinite(legacy_bias).all() & (legacy_bias > 0).all() & (legacy_bias < 1).all()):
                error_msgs.append(f'Cannot convert {legacy_key}: the old bias must be finite and strictly between 0 and 1')
            else:
                state_dict[beta_key] = torch.logit(legacy_bias.reshape(()))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, feature_sam, feature_cnn):
        feature_cnn = F.interpolate(feature_cnn, size=feature_sam.shape[-2:], mode='bilinear', align_corners=False)
        combined_features = torch.cat([feature_sam, feature_cnn], dim=1)
        attention_weights = self.sigmoid(self.attention_conv(combined_features))
        bias = self.bias_factor
        attention_weights = attention_weights * (1 - bias) + bias
        fused_features = attention_weights * feature_sam + (1 - attention_weights) * feature_cnn
        return fused_features


class FAT_Net(nn.Module):

    def __init__(self):
        super(FAT_Net, self).__init__()
        self.cnn = CNN_Module()
        self.fam = AttentionFAM()

    def forward(self, feature_sam, image):
        scale1, scale2, scale3, scale4 = self.cnn(image)
        fused_features = self.fam(feature_sam, scale3)
        return (fused_features, [scale1, scale2, scale3, scale4])


class CBAM(nn.Module):

    def __init__(self, channels, reduction_ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels // reduction_ratio, kernel_size=1, bias=False), nn.ReLU(), nn.Conv2d(channels // reduction_ratio, channels, kernel_size=1, bias=False), nn.Sigmoid())
        self.spatial_attention = nn.Sequential(nn.Conv2d(2, 1, kernel_size=kernel_size, stride=1, padding=kernel_size // 2, bias=False), nn.Sigmoid())

    def forward(self, x):
        channel_weights = self.channel_attention(x)
        x = x * channel_weights
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_weights = self.spatial_attention(torch.cat([avg_out, max_out], dim=1))
        x = x * spatial_weights
        return x


class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1, use_cbam=False):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_channels))
        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam = CBAM(out_channels)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        if self.use_cbam:
            out = self.cbam(out)
        out = self.relu(out)
        return out


class CNN_Module(nn.Module):

    def __init__(self):
        super(CNN_Module, self).__init__()
        self.block1 = ResidualBlock(3, 64, use_cbam=True)
        self.block2 = ResidualBlock(64, 128, stride=2, use_cbam=True)
        self.block3 = ResidualBlock(128, 256, stride=2, use_cbam=True)
        self.block4 = ResidualBlock(256, 512, stride=2, use_cbam=True)

    def forward(self, x):
        scale1 = self.block1(x)
        scale2 = self.block2(scale1)
        scale3 = self.block3(scale2)
        scale4 = self.block4(scale3)
        return (scale1, scale2, scale3, scale4)


def set_random_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calculate_dice_score(pred_mask, gt_mask, threshold=0):
    pred_mask = (pred_mask > threshold).astype(bool)
    gt_mask = gt_mask.astype(bool)
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    total_pixels = pred_mask.sum() + gt_mask.sum()
    if total_pixels == 0:
        return 0.0
    else:
        return 2.0 * intersection / total_pixels


def calculate_hd95(pred_mask, gt_mask, threshold=0):
    pred = (pred_mask > threshold).squeeze().astype(bool)
    gt = (gt_mask > threshold).squeeze().astype(bool)
    footprint = generate_binary_structure(pred.ndim, 1)
    pred_border = pred ^ binary_erosion(pred, structure=footprint, iterations=1)
    gt_border = gt ^ binary_erosion(gt, structure=footprint, iterations=1)
    dt_gt = distance_transform_edt(~gt_border)
    d_pred_to_gt = dt_gt[pred_border]
    hd_pred_to_gt = np.percentile(d_pred_to_gt, 95) if d_pred_to_gt.size > 0 else 0.0
    dt_pred = distance_transform_edt(~pred_border)
    d_gt_to_pred = dt_pred[gt_border]
    hd_gt_to_pred = np.percentile(d_gt_to_pred, 95) if d_gt_to_pred.size > 0 else 0.0
    return max(hd_pred_to_gt, hd_gt_to_pred)


class NpyDataset(Dataset):

    def __init__(self, data_root, bbox_shift=20):
        self.data_root = data_root
        self.gt_path = join(data_root, 'gts')
        self.img_path = join(data_root, 'imgs')
        self.gt_path_files = sorted(glob.glob(join(self.gt_path, '**/*.npy'), recursive=True))
        self.gt_path_files = [file for file in self.gt_path_files if os.path.isfile(join(self.img_path, os.path.basename(file)))]
        self.bbox_shift = bbox_shift
        print(f'number of images: {len(self.gt_path_files)}')

    def __len__(self):
        return len(self.gt_path_files)

    def __getitem__(self, index):
        img_name = os.path.basename(self.gt_path_files[index])
        img_1024 = np.load(join(self.img_path, img_name), 'r', allow_pickle=True)
        img_1024 = np.transpose(img_1024, (2, 0, 1))
        assert np.max(img_1024) <= 1.0 and np.min(img_1024) >= 0.0, 'image should be normalized to [0, 1]'
        gt = np.load(self.gt_path_files[index], 'r', allow_pickle=True)
        assert img_name == os.path.basename(self.gt_path_files[index]), 'img gt name error' + self.gt_path_files[index] + self.gt_path_files[index]
        label_ids = np.unique(gt)[1:]
        masks = []
        bboxes = []
        label_list = []
        for label_id in label_ids:
            gt2D = np.uint8(gt == label_id)
            y_indices, x_indices = np.where(gt2D > 0)
            if len(x_indices) == 0 or len(y_indices) == 0:
                continue
            x_min, x_max = (np.min(x_indices), np.max(x_indices))
            y_min, y_max = (np.min(y_indices), np.max(y_indices))
            H, W = gt2D.shape
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))
            bbox = np.array([x_min, y_min, x_max, y_max])
            masks.append(torch.tensor(gt2D[None, :, :], dtype=torch.uint8))
            bboxes.append(torch.tensor(bbox, dtype=torch.float32))
            label_list.append(label_id)
        return (torch.tensor(img_1024).float(), masks, bboxes, label_list, img_name)


def main(args):
    set_random_seed(args.seed)
    device = torch.device(args.device)
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_checkpoint)
    model = MedSAM(sam.image_encoder, sam.mask_decoder, sam.prompt_encoder, FAT_Net())
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    dataset = NpyDataset(args.data_path, bbox_shift=args.bbox_shift)
    if not len(dataset):
        raise ValueError("No paired NPY images and masks found.")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    os.makedirs(args.seg_path, exist_ok=True)
    with open(join(args.seg_path, "test_config.json"), "w") as file:
        json.dump(vars(args), file, indent=2)

    scores = []
    skipped = 0
    with open(join(args.seg_path, "results.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image Name", "label", "DICE", "HD95"])
        with torch.no_grad():
            for image, masks, boxes, labels, names in tqdm(loader):
                image = image.to(device)
                for mask, box, label in zip(masks, boxes, labels):
                    logits = model(image, box.numpy()).squeeze().cpu().numpy()
                    target = mask.squeeze().numpy()
                    if logits.shape != target.shape:
                        raise ValueError(f"Prediction/GT shape mismatch for {names[0]}")
                    # Retain the original evaluator's exclusion rule.
                    if np.all(logits == 0) or np.all(target == 0):
                        skipped += 1
                        print(f"Skipped {names[0]}, label {label.item()}: all-zero prediction or GT")
                        continue
                    dice = calculate_dice_score(logits, target)
                    hd95 = calculate_hd95(logits, target)
                    writer.writerow([f"{names[0].split('.')[0]}_label{label.item()}",
                                     label.item(), dice, hd95])
                    scores.append((dice, hd95))

    if not scores:
        raise ValueError("No samples were evaluated; check the test data and predictions.")
    scores = np.asarray(scores)
    means = scores.mean(axis=0)
    stds = scores.std(axis=0, ddof=1) if len(scores) > 1 else [float("nan")] * 2
    with open(join(args.seg_path, "summary.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Number of Cases", "Skipped", "Mean DICE", "SD DICE",
                         "Mean HD95", "SD HD95"])
        writer.writerow([len(scores), skipped, means[0], stds[0], means[1], stds[1]])
    print(f"n={len(scores)}, Dice={means[0] * 100:.4f} +/- {stds[0] * 100:.4f}%, "
          f"HD95={means[1]:.4f} +/- {stds[1]:.4f} pixels")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--data_path", required=True, help="NPY directory with imgs/ and gts/.")
    parser.add_argument("--sam_checkpoint", required=True, help="MedSAM initialization checkpoint used by training.")
    parser.add_argument("-chk", "--checkpoint", required=True, help="Training output: medsam_model_best.pth or latest.pth.")
    parser.add_argument("-o", "--seg_path", default="./outputs/isic2016")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--bbox_shift", type=int, default=20)
    args = parser.parse_args()
    if args.bbox_shift < 0:
        parser.error("--bbox_shift must be nonnegative")
    return args


if __name__ == "__main__":
    main(parse_args())
