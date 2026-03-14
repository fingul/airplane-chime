# Airplane Chime

비행기 기내 벨소리를 프로그래밍으로 생성하는 웹 앱. numpy로 사운드를 합성하고 NiceGUI로 웹에서 재생/다운로드할 수 있습니다.

## Features

- **10가지 프리셋**: Single Ding, Double Ding, Low Chime, High Chime, Ascending, Descending, Triple Chime, Soft Gong, Dual Tone, Crystal Bell
- **커스텀 디자이너**: 주파수, 하모닉스, 디케이, 밝기, 길이, 타격 횟수를 슬라이더로 조절
- **파형 시각화**: 선택한 소리의 파형을 실시간으로 표시
- **다운로드**: WAV / MP3 형식으로 다운로드
- **서버 캐시**: 생성된 소리를 캐시하고 웹에서 일괄 삭제 가능

## Quick Start

```bash
# ffmpeg 필요 (MP3 변환용)
brew install ffmpeg  # macOS

# 의존성 설치 및 실행
uv sync
uv run python main.py
```

브라우저에서 http://localhost:8080 으로 접속.

## Sound Design

- 사인파 합성 (square/saw 없음) — 부드러운 톤
- ADSR 엔벨로프 (빠른 어택, 지수적 디케이)
- 하모닉 오버톤으로 자연스러운 벨 음색
- 400-3000 Hz 범위 (귀에 잘 들리는 대역)
- -3dB 노멀라이제이션

## Tech Stack

Python 3.11 | NiceGUI | numpy | scipy | pydub | matplotlib | loguru
