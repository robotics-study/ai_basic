<div align="center">

# 🧠 artificial intelligence study

### 🌐 [robotics-study.github.io/ai_basic](https://robotics-study.github.io/ai_basic/)

신경망 구조를 정식화하고, 학습된 모델의 계산 과정을 브라우저에서 3D로 확인하는 학습 노트 (한국어/English)

*Study notes on neural network architectures, with trained models that run in the browser
and every layer drawn in 3D.*

[![Check and deploy](https://github.com/robotics-study/ai_basic/actions/workflows/deploy.yml/badge.svg)](https://github.com/robotics-study/ai_basic/actions/workflows/deploy.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6.svg)
![Inference](https://img.shields.io/badge/inference-numpy%20only-4DABCF.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

| CNN의 layer별 activation | 로봇 명령에 대한 attention | Transformer block |
|:---:|:---:|:---:|
| ![Activations of every CNN layer](docs/media/cnn.gif) | ![Cross-attention from actions to command words](docs/media/attention.gif) | ![One transformer block while generating text](docs/media/transformer.gif) |

</div>

---

## ✨ 특징

- **브라우저에서 계산**: 그림의 숫자는 모두 학습된 weight로 그 자리에서 계산한 값이다. 숫자를 그리거나 글을 입력하면 다시 계산한다.
- **3D layer 그림**: layer를 왼쪽에서 오른쪽으로 세웠다. Unit을 선택하면 입력과의 연결과 실제 계산식이 표시된다. 회전, 이동, 확대가 가능하다.
- **같은 조건의 비교**: RNN, LSTM, transformer를 같은 corpus와 같은 step 수로 학습하여 비교한다. 표의 수치는 저장소의 스크립트로 다시 측정할 수 있다.
- **두 언어 구현**: numpy와 TypeScript로 각각 구현했고, 두 구현이 같은 값을 내는지 CI에서 확인한다.

## 📚 내용

| 분야 | 페이지 | 데모 | 학습 결과 |
|---|---|---|---|
| Vision | [CNN](https://robotics-study.github.io/ai_basic/algo/cnn/?lang=ko) | 직접 그린 숫자의 분류와 layer별 activation | MNIST 테스트 정확도 98.4% |
| Sequence Models | [RNN](https://robotics-study.github.io/ai_basic/algo/rnn/?lang=ko) | 글 생성, time step별 gradient norm | 글자당 0.989 nat |
| | [LSTM](https://robotics-study.github.io/ai_basic/algo/lstm/?lang=ko) | gate와 cell의 계산, RNN과의 비교 | 글자당 0.845 nat |
| Attention | [Attention](https://robotics-study.github.io/ai_basic/algo/attention/?lang=ko) | 로봇 명령을 action sequence로 번역, 단어와 action의 alignment | 여섯 절 이하의 명령 1,000개씩 모두 정답 |
| | [Transformer](https://robotics-study.github.io/ai_basic/algo/transformer/?lang=ko) | block과 head별 attention weight, 글 생성 | 글자당 0.821 nat |
| Language Models | [LLM](https://robotics-study.github.io/ai_basic/algo/llm/?lang=ko) | BPE token, GQA, top-p sampling, KV cache | token당 1.838 nat, int8 weight 1.5 MB |
| Multimodal Models | [VLM](https://robotics-study.github.io/ai_basic/algo/vlm/?lang=ko) | 장면을 편집하며 CLIP의 caption score와 VLM의 답, 답이 참조하는 patch | 물체 1~3개 장면에서 질문 유형별 정확도 97.7% 이상 |
| | [VLA](https://robotics-study.github.io/ai_basic/algo/vla/?lang=ko) | Instruction에 따라 3D 로봇 팔이 물체를 옮김, action token의 확률 | 새 episode 200개 중 88.5% 성공 |

## 🚀 실행

```bash
cd document && yarn && yarn dev          # http://localhost:7004
cd python && uv venv && uv pip install -e ".[train,dev]" && pytest
```

## 🗂️ 구조

```
python/ai/          numpy 순전파와 PyTorch 학습 스크립트
document/src/
├── engine/         같은 계산의 TypeScript 구현
├── weights/        브라우저가 받는 weight
├── views/          3D 그림과 데모
└── pages/          본문
```

## 🔁 다시 학습하기

```bash
cd python
W=../document/src/weights
python -m ai.vision.cnn_train <MNIST .gz 폴더> $W/digits_cnn.bin
python -m ai.sequence.train_chars lstm <텍스트 파일> $W/story_lstm.bin 6000      # rnn도 같다
python -m ai.attention.train_commands $W/commands_attention.bin                  # attention 유무 비교표도 출력한다
python -m ai.attention.train_transformer <텍스트 파일> $W/story_transformer.bin
python -m ai.language.train_llm <텍스트 파일> $W/story_llm.bin                         # vocabulary도 함께 학습한다
python -m ai.multimodal.train_clip $W/scenes_clip.bin                            # --no-swaps: VLM 페이지 표 1의 둘째 줄
python -m ai.multimodal.train_vlm $W/scenes_clip.bin $W/scenes_vlm.bin
python -m ai.action.train_vla <출력> 4000 8000 --from $W/scenes_clip.bin $W/scenes_vlm.bin   # int8로 저장하면 $W/tabletop_vla.bin
python -m ai.action.train_vla <출력> 2000 6000 --hold-out cross [--co-train] [--from ...]  # VLA 페이지 표 1

python -m ai.vision.measure_cnn <MNIST .gz 폴더> $W/digits_cnn.bin                     # CNN 페이지의 표 3과 학습 정확도
python -m ai.sequence.measure_gradient_norms <텍스트 파일> $W/story_{rnn,lstm}.bin          # LSTM 페이지의 표 1, U의 singular value, forget gate의 통계
python -m ai.attention.measure_context <텍스트 파일> $W/story_{lstm,transformer}.bin   # Transformer 페이지의 표 1
python -m ai.language.measure_llm <텍스트 파일> <float32 weight> $W/story_llm.bin       # LLM 페이지의 표 1
python -m ai.multimodal.measure_vlm $W/scenes_clip.bin $W/scenes_vlm.bin              # VLM 페이지의 표 1, 2
python -m ai.action.measure_vla <weight> ...                                       # VLA 페이지의 표 1
python -m ai.export_golden <MNIST .gz 폴더> && (cd ../document && yarn check:parity)
```

## 📦 데이터

- MNIST: Y. LeCun, C. Cortes, C. J. C. Burges. 예시 버튼의 숫자 열 개는 테스트 이미지다.
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0): `TinyStoriesV2-GPT4-valid.txt`의 앞 90%로 학습하고 나머지로 loss를 측정했다.
- 로봇 명령은 `python/ai/attention/commands.py`의 규칙으로, 도형 장면은 `python/ai/multimodal/scenes.py`, 로봇 demonstration은 `python/ai/action/tabletop.py`의 규칙으로 생성한다.

## 관련 저장소

[navigation_basic](https://github.com/robotics-study/navigation_basic) · [slam_basic](https://github.com/robotics-study/slam_basic) · [mrmp_introduction](https://github.com/robotics-study/mrmp_introduction) · [reinforce_learning_basic](https://github.com/robotics-study/reinforce_learning_basic) · [modern_robotics](https://github.com/robotics-study/modern_robotics)
