# ai_basic

신경망 학습 사이트. 읽는 순서는 foundations(linear model, MLP, backpropagation, optimization, normalization, generalization), CNN, CNN architecture와 transfer learning, object detection, segmentation, language modeling과 word embedding, RNN, LSTM, attention, transformer, pretrained transformer(BERT, GPT, T5), Vision Transformer, representation learning(self-supervised), generative model(VAE, diffusion, flow matching), LLM, instruction tuning과 LoRA, reasoning, multimodal이다.

- `python/ai/<분야>/<모델>.py`: numpy 순전파. 사이트에 소스로 그대로 보이므로 주석은 영어로 쓴다. 학습은 `*_train.py`, `train_*.py`가 맡고 PyTorch를 써도 된다.
- `document/src/engine/`: 같은 계산의 TypeScript 구현. 주석은 영어. 두 구현이 같은 숫자를 내는지 `yarn check:parity`로 확인한다.
- `document/src/weights/*.bin`: 브라우저가 받는 weight. 형식은 `python/ai/core.py`에 있다. 큰 모델의 행렬은 행마다 scale을 둔 int8로 저장한다.
- `document/src/views/`: 3D 장면(`useScene` 위에 만든다)과 실험대. `document/src/pages/`: 본문. 목차와 묶음(`SECTIONS`)은 `registry.ts`.
- 상단 바, 사이드바, 목차, footer는 `ui/Shell.tsx`에 있고 자매 사이트(reinforce_learning_basic 등)와 치수와 색을 맞춘다. 새 3D 그림은 `ui/flow.ts`의 판, 관, 막대를 쓴다.
- 3D 장면은 회전, 이동, 확대와 축소를 모두 지원한다(`StageBox`). 모델의 layer를 왼쪽에서 오른쪽으로 세우고, unit을 누르면 연결선과 계산식을 보여 준다. 여러 time step을 한꺼번에 늘어놓지 않는다.
- 본문에 적는 수치는 저장소의 weight로 실제로 잰 값이어야 한다.
- 모든 수식은 `Equation`의 `terms`로 기호를 전부 설명한다.
- 본문은 교과서나 논문의 문체로 쓴다. 정의, 정식화, 분석, 실험, 한계의 순서를 따르고, 권유("~해 보자")와 비유, 과장을 쓰지 않는다. 측정값에는 측정 조건을 함께 적는다.
- 개념, 방법, 지표의 이름은 그 페이지가 인용한 논문의 용어를 쓰고 새로 만들지 않는다. 정해진 용어가 없으면 이름을 붙이지 않고 문장으로 설명한다.
- 한국어 글에서 업계가 영어로 말하는 기술 용어는 영어 그대로 쓴다. 직역하거나 소리 나는 대로 적지 않는다. "~부터 ~까지", "한눈에" 같은 상투적인 표현, em-dash 삽입구, 세미콜론 연결을 쓰지 않는다.

검증: `cd python && pytest --cov=ai && ruff check . && mypy ai`, `cd document && yarn typecheck && yarn check:parity && yarn build`. 화면은 브라우저에서 두 언어, 두 테마, 휴대폰 폭으로 확인한다.
