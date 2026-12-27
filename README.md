# ai_basic

신경망 구조에 대한 학습 노트. 각 페이지는 모델 하나의 정식화와 분석을 다루며, 학습된 파라미터로 브라우저에서 계산한 3D 시각화를 포함한다. 한국어와 영어로 제공한다.

사이트: https://robotics-study.github.io/ai_basic/

| 페이지 | 데모 | weight |
|---|---|---|
| CNN | 입력한 숫자에 대한 각 layer의 activation과 unit 하나의 계산 과정 | MNIST, 테스트 정확도 98.4%, 36 KB |
| RNN | 한 step의 layer 구조와 unit의 계산식, 글 생성, 이전 상태의 influence | TinyStories, 글자당 0.989 nat, 333 KB |
| LSTM | gate, cell, hidden layer의 구조와 unit의 계산식, RNN과의 influence 비교 | TinyStories, 글자당 0.845 nat, 1.2 MB |

다음 순서: attention, transformer, LLM, multimodal.

## 실행

```bash
cd document && yarn && yarn dev          # http://localhost:7004
cd python && uv venv && uv pip install -e ".[train,dev]" && pytest
```

## 다시 학습하기

```bash
cd python
python -m ai.vision.cnn_train <MNIST .gz 폴더> ../document/src/weights/digits_cnn.bin
python -m ai.sequence.train_chars lstm <텍스트 파일> ../document/src/weights/story_lstm.bin 6000
python -m ai.sequence.measure_influence <텍스트 파일> ../document/src/weights/story_{rnn,lstm}.bin   # 본문의 influence 표
python -m ai.export_golden <MNIST .gz 폴더> && (cd ../document && yarn check:parity)
```

## 데이터

- MNIST: Y. LeCun, C. Cortes, C. J. C. Burges. 예시 버튼의 숫자 열 개는 테스트 이미지다.
- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0): RNN과 LSTM은 `TinyStoriesV2-GPT4-valid.txt`의 앞 90%로 학습하고 나머지로 손실을 쟀다.
