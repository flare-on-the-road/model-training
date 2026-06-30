import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.ops as ops

import os
import sys
import argparse
from PIL import Image, ImageDraw, ImageFont
try:
    import pillow_avif  # avif 포맷 지원
except ImportError:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.core import YAMLConfig

CLASSES = {0: 'fire', 1: 'smoke', 2: 'carlight'}
COLORS  = {0: 'red',  1: 'green', 2: 'yellow'}

CONFIG   = r'C:/Users/ji0/learning/RT-DETR/rtdetrv2_pytorch/configs/rtdetrv2/rtdetrv2_hgnetv2_l_tunnel.yml'
BEST_PTH = r'C:/Users/ji0/learning/runs/rtdetrv3/best.pth'


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()

    def forward(self, images, orig_target_sizes):
        outputs = self.model(images)
        return self.postprocessor(outputs, orig_target_sizes)


def load_model(config, checkpoint, device):
    cfg = YAMLConfig(config, resume=checkpoint)
    ckpt = torch.load(checkpoint, map_location='cpu')
    state = ckpt['ema']['module'] if 'ema' in ckpt else ckpt['model']
    cfg.model.load_state_dict(state)
    model = Model(cfg).to(device)
    model.eval()
    return model


def infer_image(model, img_path, device, threshold=0.5, nms_iou=0.5):
    im = Image.open(img_path).convert('RGB')
    w, h = im.size
    orig_size = torch.tensor([w, h])[None].to(device)

    transforms = T.Compose([T.Resize((640, 640)), T.ToTensor()])
    im_data = transforms(im)[None].to(device)

    with torch.no_grad():
        labels, boxes, scores = model(im_data, orig_size)

    # score threshold 필터
    scr = scores[0]
    lab = labels[0][scr > threshold]
    box = boxes[0][scr > threshold]
    scrs = scr[scr > threshold]

    # NMS 후처리 (클래스별)
    if len(box) > 0:
        keep = ops.batched_nms(box, scrs, lab, nms_iou)
        lab  = lab[keep]
        box  = box[keep]
        scrs = scrs[keep]

    draw = ImageDraw.Draw(im)

    for j, b in enumerate(box):
        cls_id = lab[j].item()
        cls_name = CLASSES.get(cls_id, str(cls_id))
        color = COLORS.get(cls_id, 'white')
        draw.rectangle(list(b), outline=color, width=3)
        draw.text((b[0], b[1] - 15), f'{cls_name} {scrs[j]:.2f}', fill=color)

    return im, len(box)


def main(args):
    device = torch.device(args.device)
    model = load_model(args.config, args.checkpoint, device)
    print(f'모델 로드 완료: {args.checkpoint}')

    os.makedirs(args.output_dir, exist_ok=True)

    # 이미지 or 폴더
    if os.path.isdir(args.input):
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.avif')
        paths = sorted([os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(exts)])
    else:
        paths = [args.input]

    for path in paths:
        result_img, n_det = infer_image(model, path, device, args.threshold, args.nms_iou)
        stem, ext = os.path.splitext(os.path.basename(path))
        out_path = os.path.join(args.output_dir, f'{stem}_{ext[1:]}_result.jpg')
        result_img.save(out_path, 'JPEG', quality=95)
        print(f'{os.path.basename(path)} → 검출 {n_det}개 → {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input',      type=str, required=True, help='이미지 파일 또는 폴더')
    parser.add_argument('-c', '--config',     type=str, default=CONFIG)
    parser.add_argument('-r', '--checkpoint', type=str, default=BEST_PTH)
    parser.add_argument('-o', '--output-dir', type=str, default='./infer_results')
    parser.add_argument('-t', '--threshold',  type=float, default=0.5)
    parser.add_argument('--nms-iou',          type=float, default=0.5, dest='nms_iou')
    parser.add_argument('-d', '--device',     type=str, default='cuda')
    args = parser.parse_args()
    main(args)
