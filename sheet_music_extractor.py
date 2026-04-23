#!/usr/bin/env python3
"""
Sheet Music PDF Extractor
유튜브 영상에서 악보 영역을 감지·크롭하여 A4 PDF로 만드는 도구

사용법:
  python sheet_music_extractor.py <URL> [옵션]

예시:
  python sheet_music_extractor.py "https://youtu.be/xxx" -o output.pdf
  python sheet_music_extractor.py "https://youtu.be/xxx" -r bottom -i 0.3
  python sheet_music_extractor.py "https://youtu.be/xxx" --manual-crop 0.6 1.0
"""

import os
import sys
import io
import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader


# ────────────────────────────────────────────────────────────────────────────
# 1. 영상 다운로드
# ────────────────────────────────────────────────────────────────────────────

def download_video(url: str, out_dir: str) -> tuple[str, str]:
    """yt-dlp 로 영상 다운로드. (실제경로, 제목) 반환."""
    import yt_dlp

    out_tmpl = os.path.join(out_dir, "video.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]/best",
        "outtmpl": out_tmpl,
        "merge_output_format": "mp4",
        "quiet": False,
        "no_warnings": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get("title", "Sheet Music")

    # 실제 저장된 파일 탐색
    candidates = sorted(Path(out_dir).glob("video.*"))
    if not candidates:
        raise FileNotFoundError("다운로드된 영상 파일을 찾을 수 없습니다.")
    return str(candidates[0]), title


# ────────────────────────────────────────────────────────────────────────────
# 2. 악보 영역 감지
# ────────────────────────────────────────────────────────────────────────────

def score_region(roi: np.ndarray) -> float:
    """
    악보 가능성을 0~1 로 채점.
    기준: 수평선 밀도(오선보), 밝은 배경, 엣지 복잡도
    """
    if roi.size == 0:
        return 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    h, w = gray.shape

    # ── 엣지 → 수평선 검출 ──
    edges = cv2.Canny(gray, 40, 120)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=int(w * 0.25),
        minLineLength=int(w * 0.3),
        maxLineGap=30,
    )

    if lines is None:
        return 0.0

    # 수평에 가까운 선만 필터링 (각도 ±5°)
    h_lines_y = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 5:
            h_lines_y.append((y1 + y2) / 2)

    if len(h_lines_y) < 3:
        return 0.0

    # 수평선 개수 점수
    line_score = min(len(h_lines_y) / 15.0, 1.0)

    # 등간격 보너스 (오선보는 일정 간격)
    regularity_bonus = 0.0
    if len(h_lines_y) >= 5:
        ys = sorted(h_lines_y)
        gaps = np.diff(ys)
        gap_cv = np.std(gaps) / (np.mean(gaps) + 1e-6)
        regularity_bonus = max(0.0, 1.0 - gap_cv) * 0.5

    # 밝기 보너스 (악보는 보통 밝은 배경)
    mean_bright = np.mean(gray) / 255.0
    bright_bonus = 0.3 if mean_bright > 0.55 else 0.0

    return min(line_score + regularity_bonus + bright_bonus, 1.0)


def detect_sheet_region(
    frame: np.ndarray,
    region_hint: str = "auto",
    manual_crop: tuple | None = None,
) -> tuple[int, int, float] | None:
    """
    악보가 있는 y 범위(y1, y2)와 점수를 반환.
    manual_crop=(top_ratio, bottom_ratio) 이면 해당 구역만 사용.
    """
    h, w = frame.shape[:2]

    if manual_crop is not None:
        y1 = int(h * manual_crop[0])
        y2 = int(h * manual_crop[1])
        roi = frame[y1:y2]
        sc = score_region(roi)
        return (y1, y2, sc)

    # 자동 감지: 상단 / 하단 / 중단 중 최고 점수 구역
    candidates = {}
    if region_hint in ("auto", "top"):
        candidates["top"] = (0, h // 3)
    if region_hint in ("auto", "bottom"):
        candidates["bottom"] = (int(h * 0.6), h)
    if region_hint in ("auto", "middle"):
        candidates["middle"] = (h // 4, int(h * 0.75))

    best = None
    best_score = 0.0
    for name, (y1, y2) in candidates.items():
        sc = score_region(frame[y1:y2])
        if sc > best_score:
            best_score = sc
            best = (y1, y2)

    THRESHOLD = 0.20
    if best and best_score >= THRESHOLD:
        return best + (best_score,)
    return None


# ────────────────────────────────────────────────────────────────────────────
# 3. 프레임 추출 & 중복 제거
# ────────────────────────────────────────────────────────────────────────────

def phash(img_bgr: np.ndarray, size: int = 16) -> str:
    """Perceptual hash (평균값 이진화)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    mean = small.mean()
    return "".join("1" if v > mean else "0" for v in small.flatten())


def hamming(h1: str, h2: str) -> int:
    return sum(a != b for a, b in zip(h1, h2))


def extract_frames(
    video_path: str,
    region_hint: str = "auto",
    manual_crop: tuple | None = None,
    interval: float = 0.5,
    sim_threshold: int = 12,
    padding_px: int = 8,
    score_threshold: float = 0.20,
) -> list[np.ndarray]:
    """영상에서 악보 영역을 추출해 고유한 크롭 목록 반환."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없습니다: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(fps * interval))
    duration = total / fps

    print(f"\n[영상 정보] {duration:.1f}초 | {fps:.1f}fps | 총 {total}프레임")
    print(f"[샘플링] {interval}초 간격 → 프레임 step={step}")

    crops: list[np.ndarray] = []
    hashes: list[str] = []
    last_region: tuple | None = None
    frame_idx = 0

    while frame_idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        result = detect_sheet_region(frame, region_hint, manual_crop)

        if result and result[2] >= score_threshold:
            y1, y2, score = result
            h = frame.shape[0]
            y1c = max(0, y1 - padding_px)
            y2c = min(h, y2 + padding_px)
            crop = frame[y1c:y2c]

            ph = phash(crop)
            is_new = all(hamming(ph, prev) >= sim_threshold for prev in hashes[-5:])

            if is_new:
                crops.append(crop)
                hashes.append(ph)
                last_region = (y1c, y2c)
                t = frame_idx / fps
                print(f"  [{t:6.1f}s] 악보 감지 y={y1c}~{y2c} | score={score:.2f} | 누계={len(crops)}")

        frame_idx += step

    cap.release()
    print(f"\n총 {len(crops)}개의 고유 악보 프레임 추출 완료")
    return crops


# ────────────────────────────────────────────────────────────────────────────
# 4. PDF 생성
# ────────────────────────────────────────────────────────────────────────────

def create_pdf(crops: list[np.ndarray], output_path: str, title: str = "Sheet Music"):
    """크롭 이미지들을 A4 페이지 PDF로 묶기. 한 페이지에 여러 장 배치."""
    A4_W, A4_H = A4
    MARGIN = 12 * mm
    GAP = 6 * mm

    usable_w = A4_W - 2 * MARGIN
    usable_h = A4_H - 2 * MARGIN

    c = canvas.Canvas(output_path, pagesize=A4)
    c.setTitle(title)

    page = 1
    y_cursor = A4_H - MARGIN  # 현재 페이지에서 그릴 y 위치(상단 기준)

    for i, crop_bgr in enumerate(crops):
        # BGR → RGB → PIL
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        iw, ih = pil.size

        # 폭 맞춤 스케일
        scale = usable_w / iw
        draw_w = usable_w
        draw_h = ih * scale

        # 단일 이미지가 페이지보다 크면 높이 기준으로 추가 스케일 다운
        if draw_h > usable_h:
            scale = usable_h / ih
            draw_w = iw * scale
            draw_h = usable_h

        # 남은 공간보다 크면 새 페이지
        if y_cursor - draw_h < MARGIN:
            c.showPage()
            page += 1
            y_cursor = A4_H - MARGIN

        # 이미지 그리기
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        buf.seek(0)
        reader = ImageReader(buf)

        x = MARGIN + (usable_w - draw_w) / 2
        y = y_cursor - draw_h
        c.drawImage(reader, x, y, width=draw_w, height=draw_h, mask="auto")
        y_cursor = y - GAP

    c.save()
    print(f"PDF 저장 완료: {output_path} ({page}페이지)")


# ────────────────────────────────────────────────────────────────────────────
# 5. 메인
# ────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="유튜브 악보 영상 → A4 PDF 변환기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 자동 감지
  python sheet_music_extractor.py "https://youtu.be/xxx"

  # 하단 영역만, 0.3초 간격 샘플링
  python sheet_music_extractor.py "https://youtu.be/xxx" -r bottom -i 0.3

  # 화면 하단 60~100% 수동 크롭
  python sheet_music_extractor.py "https://youtu.be/xxx" --manual-crop 0.60 1.00

  # 중복 판정 더 엄격하게 (낮을수록 엄격)
  python sheet_music_extractor.py "https://youtu.be/xxx" -s 8
        """,
    )
    p.add_argument("url", help="YouTube 영상 URL")
    p.add_argument("-o", "--output", default="sheet_music.pdf", help="출력 PDF 경로 (기본값: sheet_music.pdf)")
    p.add_argument(
        "-r", "--region",
        choices=["auto", "top", "bottom", "middle"],
        default="auto",
        help="악보 탐색 영역 힌트 (기본값: auto)",
    )
    p.add_argument(
        "--manual-crop",
        nargs=2,
        type=float,
        metavar=("TOP_RATIO", "BOTTOM_RATIO"),
        help="수동 크롭 비율 (예: --manual-crop 0.6 1.0 → 화면 하단 40%%)",
    )
    p.add_argument(
        "-i", "--interval",
        type=float,
        default=0.5,
        help="프레임 샘플링 간격(초) (기본값: 0.5)",
    )
    p.add_argument(
        "-s", "--similarity",
        type=int,
        default=12,
        help="중복 제거 임계값 (0~256, 낮을수록 엄격, 기본값: 12)",
    )
    p.add_argument(
        "--score-threshold",
        type=float,
        default=0.20,
        help="악보 감지 최소 점수 (0~1, 기본값: 0.20)",
    )
    p.add_argument(
        "--keep-video",
        action="store_true",
        help="다운로드한 영상 파일 보존",
    )
    p.add_argument(
        "--save-frames",
        action="store_true",
        help="추출된 프레임을 PNG로 저장 (디버깅용)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    manual_crop = None
    if args.manual_crop:
        top, bot = args.manual_crop
        if not (0.0 <= top < bot <= 1.0):
            print("오류: --manual-crop 값은 0.0 이상 1.0 이하, top < bottom 이어야 합니다.")
            sys.exit(1)
        manual_crop = (top, bot)

    tmp_ctx = tempfile.TemporaryDirectory()
    tmp_dir = tmp_ctx.name

    try:
        print(f"[1/3] 영상 다운로드: {args.url}")
        video_path, title = download_video(args.url, tmp_dir)
        print(f"      제목: {title}")
        print(f"      경로: {video_path}")

        print("\n[2/3] 악보 프레임 추출 중...")
        crops = extract_frames(
            video_path,
            region_hint=args.region,
            manual_crop=manual_crop,
            interval=args.interval,
            sim_threshold=args.similarity,
            score_threshold=args.score_threshold,
        )

        if not crops:
            print(
                "\n악보 프레임을 감지하지 못했습니다.\n"
                "  - --region top/bottom/middle 로 영역을 지정해 보세요.\n"
                "  - --manual-crop 0.6 1.0 처럼 수동 크롭을 시도하세요.\n"
                "  - --score-threshold 0.1 로 임계값을 낮춰 보세요."
            )
            sys.exit(1)

        if args.save_frames:
            frames_dir = Path(args.output).stem + "_frames"
            Path(frames_dir).mkdir(exist_ok=True)
            for idx, crop in enumerate(crops):
                out_f = os.path.join(frames_dir, f"frame_{idx:04d}.png")
                cv2.imwrite(out_f, crop)
            print(f"프레임 저장: {frames_dir}/ ({len(crops)}개)")

        print(f"\n[3/3] PDF 생성: {args.output}")
        create_pdf(crops, args.output, title=title)

        print(f"\n완료! → {os.path.abspath(args.output)}")

    finally:
        if not args.keep_video:
            tmp_ctx.cleanup()
        else:
            print(f"영상 보존: {tmp_dir}")


if __name__ == "__main__":
    main()
