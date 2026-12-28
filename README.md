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
| Foundations | [Linear Model과 Maximum Likelihood](https://robotics-study.github.io/ai_basic/algo/linear-models/?lang=ko) | 두 weight에 대한 목적함수의 곡면과 gradient descent의 경로 | separable한 데이터에서 decay가 없으면 weight의 norm이 계속 증가 |
| | [Multilayer Perceptron과 근사](https://robotics-study.github.io/ai_basic/algo/mlp/?lang=ko) | 브라우저에서 학습하는 신경망의 모든 unit | XOR에서 width 2는 100번 중 15번, width 8은 100번 모두 성공 |
| | [Backpropagation과 Automatic Differentiation](https://robotics-study.github.io/ai_basic/algo/backpropagation/?lang=ko) | 입력한 식의 computational graph, forward mode와 reverse mode | layer 64개의 chain에서 저장하는 상태를 65개에서 16개로 줄임 |
| | [Optimization](https://robotics-study.github.io/ai_basic/algo/optimization/?lang=ko) | 3D 곡면 위 optimizer의 경로, arm torque를 학습하는 신경망에서의 비교 | condition number 1000에서 gradient descent 6,908 step, heavy ball 321 step |
| | [Initialization, Normalization, Residual Connection](https://robotics-study.github.io/ai_basic/algo/normalization/?lang=ko) | 최대 40개 layer의 activation과 gradient | layer 40개를 300 step 학습한 loss: residual과 layer normalization 1.2·10⁻⁴, layer normalization만 0.063 |
| | [Generalization과 Regularization](https://robotics-study.github.io/ai_basic/algo/generalization/?lang=ko) | arm torque에 대한 random feature regression과 double descent | 예제 20개에서 식과 시뮬레이션의 excess error: feature 40개 1.553, 100개 1.053으로 일치 |
| Vision | [CNN](https://robotics-study.github.io/ai_basic/algo/cnn/?lang=ko) | 직접 그린 숫자의 분류와 layer별 activation | MNIST 테스트 정확도 98.4% |
| | [CNN Architecture와 Transfer Learning](https://robotics-study.github.io/ai_basic/algo/cnn-architectures/?lang=ko) | VGG, ResNet, MobileNet, EfficientNet, ConvNeXt의 block별 비용과 receptive field | class당 50장으로 학습한 정확도가 fine-tuning 67.6%, 무작위 초깃값 54.4% |
| | [Object Detection](https://robotics-study.github.io/ai_basic/algo/object-detection/?lang=ko) | class별 확률과 box, NMS와 일대일 matching, precision-recall curve | 합성 장면 1,000장에서 AP 85.9% |
| | [Segmentation과 Dense Prediction](https://robotics-study.github.io/ai_basic/algo/segmentation/?lang=ko) | U-Net의 모든 activation, skip connection 유무 비교, point prompt | 합성 장면 1,000장에서 mIoU 95.5% |
| Sequence Models | [Language Modeling과 Word Embedding](https://robotics-study.github.io/ai_basic/algo/word-embeddings/?lang=ko) | 입력한 글로 추정하는 n-gram 모델, word vector의 3D 그림과 analogy | perplexity: 5-gram Kneser–Ney 15.5, neural language model 18.0 |
| | [RNN](https://robotics-study.github.io/ai_basic/algo/rnn/?lang=ko) | 글 생성, time step별 gradient norm | 글자당 0.989 nat |
| | [LSTM](https://robotics-study.github.io/ai_basic/algo/lstm/?lang=ko) | gate와 cell의 계산, RNN과의 비교 | 글자당 0.845 nat |
| Attention | [Attention](https://robotics-study.github.io/ai_basic/algo/attention/?lang=ko) | 로봇 명령을 action sequence로 번역, 단어와 action의 alignment | 여섯 절 이하의 명령 1,000개씩 모두 정답 |
| | [Transformer](https://robotics-study.github.io/ai_basic/algo/transformer/?lang=ko) | block과 head별 attention weight, 글 생성 | 글자당 0.821 nat |
| | [Pretrained Transformer: BERT, GPT, T5](https://robotics-study.github.io/ai_basic/algo/pretraining/?lang=ko) | masked, causal, span 모델의 attention mask와 빈칸 예측 | 빈칸 정확도: masked 55.6%, causal 41.6%, span 33.0% |
| | [Vision Transformer](https://robotics-study.github.io/ai_basic/algo/vision-transformer/?lang=ko) | block과 head별 attention map, patch와 position embedding의 재배열, CNN과의 비교 | 학습 이미지 300장에서 91.0% (CNN 94.9%), 60,000장에서 98.4% (CNN 98.9%) |
| Representation Learning | [Self-Supervised Visual Representation](https://robotics-study.github.io/ai_basic/algo/self-supervised/?lang=ko) | 학습 중 구면 위의 embedding, 목적함수 여섯 가지의 collapse 비교 | label 100장의 linear probe 91.7% (무작위 weight 74.1%, supervised 학습 92.0%) |
| Generative Models | [Variational Autoencoder](https://robotics-study.github.io/ai_basic/algo/vae/?lang=ko) | 숫자 이미지의 2차원 latent space, 선택한 점의 decoder 출력 | β = 1에서 ELBO −145.5 nat, log p(x) −141.6 nat |
| | [Diffusion Model](https://robotics-study.github.io/ai_basic/algo/diffusion/?lang=ko) | 평면 위의 점에 대한 DDIM과 확률적 sampler, U-Net의 숫자 생성 | 20 step으로 생성한 숫자의 93.3%를 CNN이 지정한 class로 분류 |
| | [Flow Matching](https://robotics-study.github.io/ai_basic/algo/flow-matching/?lang=ko) | diffusion 경로, 직선 경로, rectified flow의 비교 | rectified flow는 Euler step 한 번의 오차 0.11 (직선 경로 1.21) |
| Language Models | [LLM](https://robotics-study.github.io/ai_basic/algo/llm/?lang=ko) | BPE token, GQA, top-p sampling, KV cache | token당 1.838 nat, int8 weight 1.5 MB |
| | [Instruction Tuning과 LoRA](https://robotics-study.github.io/ai_basic/algo/instruction-tuning/?lang=ko) | LoRA의 두 행렬과 singular value, 요청한 단어로 쓰는 문장 | 요청 단어 사용률: pretrained 8.9%, LoRA(rank 8) 30.8%, 전체 weight 57.2% |
| | [Reasoning과 Test-Time Compute](https://robotics-study.github.io/ai_basic/algo/reasoning/?lang=ko) | 덧셈 풀이의 sample, majority vote와 verifier | block 1개 모델의 덧셈 정확도가 scratchpad로 88.5%에서 100%로 증가 |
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
python -m ai.vision.train_detection $W/shapes_detector.bin 3000 2                  # 뒤의 숫자는 step 수와 focal loss의 gamma
python -m ai.vision.train_segmentation $W/shapes_unet_skip.bin skip                # plain, dice, prompt도 같다
python -m ai.sequence.train_chars lstm <텍스트 파일> $W/story_lstm.bin 6000      # rnn도 같다
python -m ai.attention.train_commands $W/commands_attention.bin                  # attention 유무 비교표도 출력한다
python -m ai.attention.train_transformer <텍스트 파일> $W/story_transformer.bin
python -m ai.vision.train_vit <MNIST .gz 폴더> $W/digits_vit.bin 7500
python -m ai.representation.train_ssl <MNIST .gz 폴더> $W/digits_ssl.bin               # 목적함수 여섯 가지
python -m ai.generative.train_vae <MNIST .gz 폴더> $W                             # β마다 digits_vae_{1,4,16}.bin
python -m ai.generative.train_unet <MNIST .gz 폴더> $W/digits_unet.bin 3500
python -m ai.generative.train_flow $W/flow_rectified.bin
python -m ai.language.train_llm <텍스트 파일> $W/story_llm.bin                         # vocabulary도 함께 학습한다
python -m ai.sequence.train_embeddings <텍스트 파일> $W/word_vectors.bin
python -m ai.attention.train_pretraining masked <텍스트 파일> $W/pretrained_masked.bin 10000    # causal, span도 같다
python -m ai.language.train_lora <텍스트 파일> $W/story_llm.bin $W/story_lora.bin         # rank 1, 2, 4, 8
python -m ai.language.train_reasoning direct $W/addition_direct.bin                # scratchpad도 같다. 마지막 인자로 block의 수를 정한다
python -m ai.multimodal.train_clip $W/scenes_clip.bin                            # --no-swaps: VLM 페이지 표 1의 둘째 줄
python -m ai.multimodal.train_vlm $W/scenes_clip.bin $W/scenes_vlm.bin
python -m ai.action.train_vla <출력> 4000 8000 --from $W/scenes_clip.bin $W/scenes_vlm.bin   # int8로 저장하면 $W/tabletop_vla.bin
python -m ai.action.train_vla <출력> 2000 6000 --hold-out cross [--co-train] [--from ...]  # VLA 페이지 표 1

python -m ai.foundations.measure_linear_mlp_autodiff                               # Foundations 앞 세 페이지의 표
python -m ai.foundations.measure_training                                          # Foundations 뒤 세 페이지의 표
python -m ai.foundations.export_golden                                             # check-parity가 읽는 값
python -m ai.generative.measure_vae <MNIST .gz 폴더> collapse                       # VAE 페이지의 표 1, 2
python -m ai.generative.measure_diffusion <MNIST .gz 폴더> 1000                     # Diffusion Model 페이지의 표
python -m ai.generative.measure_flow                                               # Flow Matching 페이지의 표
python -m ai.generative.export_golden                                              # check-parity가 읽는 값
python -m ai.vision.measure_cnn <MNIST .gz 폴더> $W/digits_cnn.bin                     # CNN 페이지의 표 2와 학습 정확도
python -m ai.vision.measure_architectures $W/digits_cnn.bin                        # CNN Architecture 페이지의 표
python -m ai.vision.measure_detection <weight> ...                                 # Object Detection 페이지의 표
python -m ai.vision.measure_segmentation <weight> ...                              # Segmentation 페이지의 표
python -m ai.vision.export_golden                                                  # check-parity가 읽는 값
python -m ai.vision.measure_vit <MNIST .gz 폴더> size 1000                           # Vision Transformer 페이지의 표. rate, order, distill, position도 같다
python -m ai.representation.measure_ssl <MNIST .gz 폴더> 0                           # Self-Supervised 페이지의 표 2. 마지막 인자는 seed
python -m ai.representation.export_golden                                          # check-parity가 읽는 값
python -m ai.sequence.measure_gradient_norms <텍스트 파일> $W/story_{rnn,lstm}.bin          # LSTM 페이지의 표 1, U의 singular value, forget gate의 통계
python -m ai.attention.measure_context <텍스트 파일> $W/story_{lstm,transformer}.bin   # Transformer 페이지의 표 1
python -m ai.language.measure_llm <텍스트 파일> <float32 weight> $W/story_llm.bin       # LLM 페이지의 표 1
python -m ai.sequence.measure_words <텍스트 파일> [ngrams] [neural] [pmi] [analogies]   # Language Modeling 페이지의 표
python -m ai.attention.measure_pretraining <텍스트 파일> $W                            # Pretrained Transformer 페이지의 표
python -m ai.language.measure_lora <텍스트 파일> $W/story_llm.bin $W/story_lora.bin      # Instruction Tuning 페이지의 표
python -m ai.language.measure_reasoning $W                                         # Reasoning 페이지의 표
python -m ai.language.export_golden                                                # check-parity가 읽는 값
python -m ai.multimodal.measure_vlm $W/scenes_clip.bin $W/scenes_vlm.bin              # VLM 페이지의 표 1, 2
python -m ai.action.measure_vla <weight> ...                                       # VLA 페이지의 표 1
python -m ai.export_golden <MNIST .gz 폴더> && (cd ../document && yarn check:parity)
```

## 📦 데이터

- MNIST: Y. LeCun, C. Cortes, C. J. C. Burges. 예시 버튼의 숫자 열 개는 테스트 이미지다.
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0): `TinyStoriesV2-GPT4-valid.txt`의 앞 90%로 학습하고 나머지로 loss를 측정했다.
- 로봇 명령은 `python/ai/attention/commands.py`의 규칙으로, 도형 장면은 `python/ai/multimodal/scenes.py`와 `python/ai/vision/shapes.py`, 로봇 demonstration은 `python/ai/action/tabletop.py`의 규칙으로 생성한다.

## 관련 저장소

[navigation_basic](https://github.com/robotics-study/navigation_basic) · [slam_basic](https://github.com/robotics-study/slam_basic) · [mrmp_introduction](https://github.com/robotics-study/mrmp_introduction) · [reinforce_learning_basic](https://github.com/robotics-study/reinforce_learning_basic) · [modern_robotics](https://github.com/robotics-study/modern_robotics)
