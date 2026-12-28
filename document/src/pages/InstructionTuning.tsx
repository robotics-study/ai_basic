import {T, useLang, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import LoraLab from "../views/LoraLab"
import python from "../../../python/ai/language/lora.py?raw"
import training from "../../../python/ai/language/train_lora.py?raw"
import typescript from "../engine/lora.ts?raw"

const RL = "https://robotics-study.github.io/reinforce_learning_basic/algo"

const InstructionTuning = () => {
    const t = useTr()
    const query = useLang() === "ko" ? "?lang=ko" : ""
    return (
        <>
            <T en={<p>
                A pretrained language model continues text. Instruction tuning trains it further on pairs of a request and an answer, so that it answers requests. This page defines the objective and the format of the data, and then
                analyzes three methods that train only a small number of parameters: adapters, LoRA and prefix tuning. For LoRA the gradient and the rank of the update are derived, and a language model with a trained adapter runs in the browser.
            </p>} ko={<p>
                Pretrained language model은 글을 이어 쓴다. Instruction tuning은 요청과 답의 쌍으로 이 모델을 더 학습하여 요청에 답하게 만든다. 이 페이지에서는 목적함수와 데이터의 형식을 정의하고, 적은 수의 파라미터만 학습하는 세 방법인
                adapter, LoRA, prefix tuning을 분석한다. LoRA에 대해서는 gradient와 update의 rank를 유도하고, 학습한 adapter를 더한 language model을 브라우저에서 실행한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given are a pretrained model <M x="p_\theta"/> and pairs <M x="(x, y)"/> of a prompt and an answer. The model is to assign a high probability to the answer given the prompt. Prompt and answer are concatenated into one token sequence{" "}
                <M x="w_1, \dots, w_T"/>, in which the first <M x="n"/> tokens are the prompt. The loss counts only the tokens of the answer:
            </p>} ko={<p>
                Pretrained 모델 <M x="p_\theta"/>와 prompt와 답의 쌍 <M x="(x, y)"/>이 주어진다. 목표는 prompt가 주어졌을 때 답의 확률을 높이는 것이다. Prompt와 답을 이어 붙여 token sequence <M x="w_1, \dots, w_T"/>를 만들고, 처음{" "}
                <M x="n"/>개 token을 prompt라 하자. Loss에는 답의 token만 넣는다.
            </p>}/>
            <Equation x="\mathcal{L}_{\text{SFT}}(\theta) = -\frac{\sum_{t=2}^{T} m_t \log p_\theta(w_t \mid w_{<t})}{\sum_{t=2}^{T} m_t}, \qquad m_t = \begin{cases} 1 & t > n \\ 0 & t \le n \end{cases}" terms={[
                ["w_t", t("token t of prompt and answer", "prompt와 답을 이은 sequence의 t번째 token")],
                ["n", t("number of tokens of the prompt", "prompt의 token 수")],
                ["T", t("total number of tokens, including the end token of the answer", "답의 종료 token을 포함한 전체 token 수")],
                ["m_t", t("new term: loss mask", "새로 추가된 항. Loss mask")],
            ]}/>
            <T en={<p>
                By the product rule, the numerator is <M x="-\log p_\theta(y \mid x)"/>, the conditional negative log-likelihood of the answer. Without the mask it would be <M x="-\log p_\theta(y \mid x) - \log p_\theta(x)"/>, and the model
                would also be trained to produce requests. The attention is not affected by the mask. The answer tokens read the prompt, and the gradient passes through the states of the prompt. The end token must have a target.
                Otherwise the model never learns to stop.
            </p>} ko={<p>
                확률의 곱셈 정리에 의해 분자는 답의 조건부 negative log-likelihood인 <M x="-\log p_\theta(y \mid x)"/>이다. Mask가 없으면 <M x="-\log p_\theta(y \mid x) - \log p_\theta(x)"/>가 되어 요청을 만들어 내는 것도 학습한다. Loss mask는
                attention에 영향을 주지 않는다. 답의 token은 prompt를 읽고, gradient는 prompt의 state를 지나간다. 종료 token에도 target이 있어야 한다. 그러지 않으면 모델은 답을 끝내는 것을 배우지 못한다.
            </p>}/>
            <Example title={t("alignment of targets", "target의 정렬")}>
                <T en={<p>
                    A causal model predicts at each position the token after it. Let the prompt be the tokens <M x="1, 2, 3"/>, the answer <M x="4, 5"/> and the end token 0. The input is <M x="1, 2, 3, 4, 5"/> and the targets are{" "}
                    <M x="-, -, 4, 5, 0"/>, where the dash marks a position outside the loss. The last token of the prompt has a target, because it predicts the first token of the answer. Assigning the mask to the input tokens instead of the targets would lose this token.
                    If the model gives the probabilities 0.5, 0.25 and 0.5 to the three targets, the loss is <M x="-\tfrac13 \log 0.0625 = 0.924"/>.
                </p>} ko={<p>
                    Causal 모델은 각 위치에서 그다음 token을 예측한다. Prompt가 token <M x="1, 2, 3"/>, 답이 <M x="4, 5"/>, 종료 token이 0이라 하자. 입력은 <M x="1, 2, 3, 4, 5"/>이고 target은 <M x="-, -, 4, 5, 0"/>이다. 여기서 -는 loss에
                    들어가지 않는 위치이다. Prompt의 마지막 token은 답의 첫 token을 예측하므로 target이 있다. Mask를 target이 아니라 입력 token을 기준으로 적용하면 이 token이 빠진다. 모델이 세 target에 확률 0.5, 0.25, 0.5를 부여하면 loss는{" "}
                    <M x="-\tfrac13 \log 0.0625 = 0.924"/>이다.
                </p>}/>
            </Example>

            <h2>{t("Chat Templates and Data", "Chat template과 데이터")}</h2>
            <Definition title="chat template">
                <T en={<p>
                    A chat template is a function that maps a list of messages, each with a role such as system, user or assistant, to one token sequence. It marks the beginning and the end of each message.
                </p>} ko={<p>
                    Chat template은 메시지의 목록을 token sequence 하나로 바꾸는 함수이다. 메시지마다 system, user, assistant와 같은 역할이 있으며, template은 각 메시지의 시작과 끝을 표시한다.
                </p>}/>
            </Definition>
            <T en={<p>The model on this page uses the template</p>} ko={<p>이 페이지의 모델은 다음 template을 쓴다.</p>}/>
            <pre className="pseudocode"><code>{"<|endoftext|>User: Write one sentence with the words dog, ball and park.\nAssistant: The dog ... <|endoftext|>"}</code></pre>
            <T en={<>
                <p>
                    Three properties matter in practice. The template at inference must equal the template of the training, since a different separator is an input the model has not seen. In a conversation with several turns, the loss mask is 1 for all
                    messages of the assistant and 0 for the others. And the markers should be special tokens that the tokenizer never produces from the text of a user. If a user could write the marker of another role, the text of the user would be read as a message of that role.
                    The template above does not meet this requirement, since the base model has a single special token. Its roles are ordinary text, which is acceptable only for this experiment.
                </p>
                <p>
                    The pairs can be written by people, converted from existing data sets with templates (Wei et al., 2021), or generated by a language model from a few examples (Wang et al., 2022). The objective is the same in all cases. It treats every deviation from the
                    reference answer alike, even if another answer is as good. The next stage, reinforcement learning from human feedback, uses comparisons of answers instead (Ouyang et al., 2022). It is derived on the pages{" "}
                    <a href={`${RL}/rlhf${query}`}>RLHF</a> and <a href={`${RL}/dpo${query}`}>DPO</a> of the reinforcement learning notes.
                </p>
            </>} ko={<>
                <p>
                    실제 사용에서는 세 가지가 중요하다. Inference의 template은 학습의 template과 같아야 한다. 구분 기호가 다르면 모델이 본 적 없는 입력이 된다. 여러 차례 주고받는 대화에서는 assistant의 모든 메시지에서 loss mask가 1이고 나머지에서는 0이다. 또 구분
                    기호는 사용자의 글에서 tokenizer가 만들어 낼 수 없는 특수 token이어야 한다. 사용자가 다른 역할의 기호를 적을 수 있으면 그 글이 다른 역할의 메시지로 읽힌다. 위의 template은 이 조건을 만족하지 않는다. Base 모델에
                    특수 token이 하나뿐이므로 역할을 일반 글자로 적었으며, 이는 이 실험에서만 허용할 수 있는 방식이다.
                </p>
                <p>
                    쌍은 사람이 작성하거나, 기존 데이터셋을 template으로 변환하거나(Wei et al., 2021), 몇 개의 예시로부터 language model이 생성하게 하여(Wang et al., 2022) 얻는다. 어느 경우나 목적함수는 같다. 이 목적함수는 다른 답이 기준 답만큼 좋더라도 기준 답과
                    다르면 모두 똑같이 취급한다. 다음 단계인 RLHF(reinforcement learning from human feedback)는 답의 비교를 이용한다(Ouyang et al., 2022). 유도 과정은 강화학습 노트의 <a href={`${RL}/rlhf${query}`}>RLHF</a>와{" "}
                    <a href={`${RL}/dpo${query}`}>DPO</a> 페이지에 있다.
                </p>
            </>}/>

            <h2>{t("The Cost of Full Fine-Tuning", "Full fine-tuning의 비용")}</h2>
            <T en={<p>
                Training all weights with Adam stores for each parameter the weight, the gradient and two running means. In 32-bit precision this requires 16 bytes per parameter, which is 112 GB for a model of 7 billion parameters without any activations.
                Moreover, every task needs its own copy of the weights. If only a fraction <M x="\rho"/> of the parameters is trained, the memory per parameter falls to <M x="4 + 12\rho"/> bytes, and a task is stored as the small
                trained part alone. The following methods choose this part differently.
            </p>} ko={<p>
                Adam으로 모든 weight를 학습하면 파라미터마다 weight, gradient, 두 개의 이동 평균을 저장한다. 32-bit이면 파라미터당 16바이트이고, 파라미터가 70억 개인 모델에서는 activation을 빼고도 112 GB가 필요하다. 또 task마다 weight 전체를 따로 저장해야 한다. 전체의 일부{" "}
                <M x="\rho"/>만 학습하면 파라미터당 메모리는 <M x="4 + 12\rho"/>바이트로 줄고, task마다 학습한 작은 부분만 저장하면 된다. 다음 방법들은 이 부분을 서로 다르게 정한다.
            </p>}/>

            <h2>Adapters</h2>
            <T en={<p>Houlsby et al. (2019) insert small networks into the frozen blocks. An adapter after a sublayer with the output <M x="h \in \mathbb{R}^d"/> computes</p>}
               ko={<p>Houlsby et al.(2019)은 고정된 block 안에 작은 신경망을 넣는다. 출력이 <M x="h \in \mathbb{R}^d"/>인 sublayer 다음의 adapter는 다음을 계산한다.</p>}/>
            <Equation x="h' = h + U \varphi(D h), \qquad D \in \mathbb{R}^{r \times d}, \quad U \in \mathbb{R}^{d \times r}" terms={[
                ["h, h'", t("output of the sublayer before and after the adapter", "adapter를 지나기 전과 후의 sublayer 출력")],
                ["D, U", t("new term: trained matrices, initialized near 0", "새로 추가된 항. 학습하는 행렬. 0에 가까운 값에서 시작한다")],
                ["r", t("width of the bottleneck, much smaller than d", "bottleneck의 폭. d보다 훨씬 작다")],
                ["\\varphi", t("nonlinearity", "비선형 함수")],
            ]}/>
            <T en={<p>
                An adapter has about <M x="2rd"/> parameters and is close to the identity at the start, so training begins at the pretrained model. Since it contains a nonlinearity, it cannot be merged into the existing matrices. It remains an additional
                layer, whose computation is performed after the sublayer for every generated token.
            </p>} ko={<p>
                Adapter 하나의 파라미터는 약 <M x="2rd"/>개이고, 처음에는 identity에 가까우므로 학습은 pretrained 모델에서 출발한다. 비선형 함수가 들어 있어 기존 행렬에 합칠 수 없다. 따라서 추가 layer로 남으며, token을 생성할 때마다 sublayer 다음에 이 계산을 해야
                한다.
            </p>}/>

            <h2>LoRA</h2>
            <T en={<p>LoRA (Hu et al., 2021) replaces a frozen matrix by the sum of this matrix and a trained low-rank product:</p>}
               ko={<p>LoRA(Hu et al., 2021)는 고정된 행렬을, 그 행렬과 학습하는 low-rank 곱의 합으로 대체한다.</p>}/>
            <Equation x="W' = W + s B A, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r}, \quad A \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad s = \frac{\alpha}{r}" terms={[
                ["W", t("frozen pretrained matrix", "고정된 pretrained 행렬")],
                ["A, B", t("new term: trained matrices. A starts from random values and B from 0", "새로 추가된 항. 학습하는 행렬. A는 무작위 값, B는 0에서 시작한다")],
                ["r", t("largest possible rank of the update", "update가 가질 수 있는 최대 rank")],
                ["s, \\alpha", t("scale of the update and the constant that determines it", "update의 배율과 이를 정하는 상수")],
                ["d_{\\text{in}}, d_{\\text{out}}", t("dimensions of the matrix", "행렬의 차원")],
            ]}/>
            <T en={<p>
                The number of trained parameters is <M x="r(d_{\text{in}} + d_{\text{out}})"/> instead of <M x="d_{\text{in}} d_{\text{out}}"/>. Because the update is linear, <M x="W'"/> can be computed once after training and
                replaces <M x="W"/>, so inference has no additional cost.
            </p>} ko={<p>
                학습하는 파라미터는 <M x="d_{\text{in}} d_{\text{out}}"/>개가 아니라 <M x="r(d_{\text{in}} + d_{\text{out}})"/>개이다. Update가 선형이므로 학습이 끝난 뒤 <M x="W'"/>을 한 번 계산하여 <M x="W"/>를 대체할 수 있고, inference 비용은 늘지 않는다.
            </p>}/>
            <h3>{t("Gradient", "Gradient")}</h3>
            <Theorem title={t("gradient of the factors", "두 인자의 gradient")}>
                <T en={<p>Let <M x="G = \partial \mathcal{L} / \partial W'"/> be the gradient that full fine-tuning would use. Then</p>}
                   ko={<p>Full fine-tuning이 쓰는 gradient를 <M x="G = \partial \mathcal{L} / \partial W'"/>이라 하면 다음이 성립한다.</p>}/>
                <Equation x="\frac{\partial \mathcal{L}}{\partial A} = s\, B^{\top} G, \qquad \frac{\partial \mathcal{L}}{\partial B} = s\, G A^{\top}" terms={[
                    ["G", t("new term: gradient of the loss with respect to the complete matrix", "새로 추가된 항. 전체 행렬에 대한 loss의 gradient")],
                    ["s", t("scale of the update", "update의 배율")],
                    ["A, B", t("trained factors", "학습하는 두 인자")],
                ]}/>
                <T en={<p>
                    At the initialization <M x="B = 0"/>, the first step of gradient descent with learning rate <M x="\eta"/> leaves <M x="A"/> unchanged and changes the matrix by <M x="\Delta W = -\eta s^2\, G A^{\top} A"/>.
                </p>} ko={<p>
                    <M x="B = 0"/>으로 초기화하면 learning rate가 <M x="\eta"/>인 gradient descent의 첫 step에서 <M x="A"/>는 바뀌지 않고, 행렬은 <M x="\Delta W = -\eta s^2\, G A^{\top} A"/>만큼 바뀐다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    For small changes, <M x="d\mathcal{L} = \operatorname{tr}(G^{\top} dW')"/> with <M x="dW' = s\,(dB\, A + B\, dA)"/>. The trace is invariant under cyclic permutation, so{" "}
                    <M x="d\mathcal{L} = \operatorname{tr}\big((s\, G A^{\top})^{\top} dB\big) + \operatorname{tr}\big((s\, B^{\top} G)^{\top} dA\big)"/>, and the factors are the gradients. For <M x="B = 0"/> the gradient of <M x="A"/> vanishes. The step{" "}
                    <M x="B = -\eta s\, G A^{\top}"/> changes <M x="W'"/> by <M x="s B A = -\eta s^2\, G A^{\top} A"/>.
                </p>} ko={<p>
                    작은 변화에 대해 <M x="d\mathcal{L} = \operatorname{tr}(G^{\top} dW')"/>이고 <M x="dW' = s\,(dB\, A + B\, dA)"/>이다. Trace는 순환 치환에 대해 불변이므로{" "}
                    <M x="d\mathcal{L} = \operatorname{tr}\big((s\, G A^{\top})^{\top} dB\big) + \operatorname{tr}\big((s\, B^{\top} G)^{\top} dA\big)"/>이고, 여기에서 두 gradient를 읽을 수 있다. <M x="B = 0"/>이면 <M x="A"/>의 gradient는 0이다. 한 step 뒤{" "}
                    <M x="B = -\eta s\, G A^{\top}"/>이므로 <M x="W'"/>은 <M x="s B A = -\eta s^2\, G A^{\top} A"/>만큼 바뀐다.
                </p>}/>
            </Proof>
            <T en={<p>
                If both factors started at 0, both gradients would vanish and training could not begin. With <M x="B = 0"/> alone, the model at the start equals the pretrained one, and <M x="B"/> receives a gradient. The first step applies the full gradient
                after projecting its rows with <M x="A^{\top} A"/>. If the entries of <M x="A"/> are independent with mean 0 and variance <M x="1/d_{\text{in}}"/>, then <M x="\mathbb{E}[A^{\top} A] = \tfrac{r}{d_{\text{in}}} I"/> and
            </p>} ko={<p>
                두 인자가 모두 0에서 시작하면 두 gradient가 모두 0이어서 학습이 진행되지 않는다. <M x="B"/>만 0이면 처음의 모델은 pretrained 모델과 같고 <M x="B"/>는 gradient를 받는다. 첫 step은 full gradient의 각 행에 <M x="A^{\top} A"/>를 곱하여 적용하는 것과 같다.{" "}
                <M x="A"/>의 원소가 서로 독립이고 평균이 0, 분산이 <M x="1/d_{\text{in}}"/>이면 <M x="\mathbb{E}[A^{\top} A] = \tfrac{r}{d_{\text{in}}} I"/>이고 다음이 성립한다.
            </p>}/>
            <Equation x="\mathbb{E}[\Delta W] = -\eta\, \frac{s^2 r}{d_{\text{in}}}\, G = -\eta\, \frac{\alpha^2}{r\, d_{\text{in}}}\, G" terms={[
                ["\\Delta W", t("change of the matrix in the first step of gradient descent", "gradient descent 첫 step에서 행렬의 변화")],
                ["\\eta", t("learning rate", "learning rate")],
                ["r", t("rank", "rank")],
                ["\\alpha", t("constant of the scale s = α/r", "배율 s = α/r의 상수")],
            ]}/>
            <T en={<p>
                With <M x="s = \alpha / r"/> the expected first step decreases as <M x="1/r"/>. Kalajdzievski (2023) proposes <M x="s = \alpha/\sqrt{r}"/>, for which this expression does not depend on the rank. The argument concerns gradient descent. Adam
                normalizes the gradients of <M x="A"/> and <M x="B"/>, which changes the dependence.
            </p>} ko={<p>
                <M x="s = \alpha / r"/>이면 첫 step의 기댓값은 <M x="1/r"/>에 비례하여 작아진다. Kalajdzievski(2023)는 이 값이 rank에 의존하지 않는 <M x="s = \alpha/\sqrt{r}"/>을 제안했다. 이 논의는 gradient descent에 대한 것이다. Adam은 <M x="A"/>와{" "}
                <M x="B"/>의 gradient를 normalize하므로 의존 관계가 달라진다.
            </p>}/>
            <Example title={t("rank 1 in two dimensions", "2차원에서 rank 1")}>
                <T en={<p>
                    Let <M x="G = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"/>, <M x="A = (1 \;\; 0)"/>, <M x="B = 0"/>, <M x="s = 1"/> and <M x="\eta = 0.1"/>. The gradient of <M x="B"/> is{" "}
                    <M x="G A^{\top} = (1, 3)^{\top}"/>, so <M x="B = (-0.1, -0.3)^{\top}"/> and <M x="\Delta W = \begin{pmatrix} -0.1 & 0 \\ -0.3 & 0 \end{pmatrix}"/>. Full fine-tuning would change both columns. The loss changes in first order
                    by <M x="\operatorname{tr}(G^{\top} \Delta W) = -0.1 - 0.9 = -1"/> instead of <M x="-0.1 \cdot 30 = -3"/>. In the second step <M x="B \neq 0"/>, and the row <M x="A"/> begins to turn.
                </p>} ko={<p>
                    <M x="G = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"/>, <M x="A = (1 \;\; 0)"/>, <M x="B = 0"/>, <M x="s = 1"/>, <M x="\eta = 0.1"/>이라 하자. <M x="B"/>의 gradient는{" "}
                    <M x="G A^{\top} = (1, 3)^{\top}"/>이므로 <M x="B = (-0.1, -0.3)^{\top}"/>이고 <M x="\Delta W = \begin{pmatrix} -0.1 & 0 \\ -0.3 & 0 \end{pmatrix}"/>이다. Full fine-tuning이면 두 열이 모두 바뀐다. Loss의 1차 변화는{" "}
                    <M x="-0.1 \cdot 30 = -3"/>이 아니라 <M x="\operatorname{tr}(G^{\top} \Delta W) = -0.1 - 0.9 = -1"/>이다. 둘째 step에서는 <M x="B \neq 0"/>이므로 행 <M x="A"/>의 방향도 바뀌기 시작한다.
                </p>}/>
            </Example>
            <h3>{t("Rank of the Update", "Update의 rank")}</h3>
            <Theorem title={t("what a low-rank update can represent", "low-rank update로 나타낼 수 있는 변화")}>
                <T en={<ol>
                    <li>The update <M x="s B A"/> has rank at most <M x="r"/>.</li>
                    <li>Let <M x="\Delta"/> be a matrix with singular values <M x="\sigma_1 \ge \sigma_2 \ge \cdots"/>. The smallest error <M x="\lVert \Delta - s B A \rVert_F^2"/> over all <M x="A, B"/> is <M x="\sum_{i > r} \sigma_i^2"/>.</li>
                    <li>The gradient <M x="G"/> of a batch has at most the rank <M x="N"/>, the number of tokens that pass through the matrix.</li>
                </ol>} ko={<ol>
                    <li>Update <M x="s B A"/>의 rank는 <M x="r"/> 이하이다.</li>
                    <li>Singular value가 <M x="\sigma_1 \ge \sigma_2 \ge \cdots"/>인 행렬 <M x="\Delta"/>에 대해, 모든 <M x="A, B"/> 가운데 가장 작은 오차 <M x="\lVert \Delta - s B A \rVert_F^2"/>은 <M x="\sum_{i > r} \sigma_i^2"/>이다.</li>
                    <li>한 batch의 gradient <M x="G"/>의 rank는 이 행렬을 지나는 token의 수 <M x="N"/> 이하이다.</li>
                </ol>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Every column of <M x="BA"/> is a linear combination of the <M x="r"/> columns of <M x="B"/>, which proves the first claim. Conversely every matrix of rank at most <M x="r"/> can be written as <M x="sBA"/>, so the second claim is the theorem of
                    Eckart &amp; Young (1936) on the best approximation of given rank. For the third, the layer computes <M x="z_t = W' x_t"/> for each token, and the chain rule gives{" "}
                    <M x="G = \sum_{t=1}^{N} \delta_t x_t^{\top}"/> with <M x="\delta_t = \partial \mathcal{L}/\partial z_t"/>, a sum of <M x="N"/> matrices of rank at most 1.
                </p>} ko={<p>
                    <M x="BA"/>의 모든 열은 <M x="B"/>의 열 <M x="r"/>개의 linear combination이므로 첫째 명제가 성립한다. 거꾸로 rank가 <M x="r"/> 이하인 모든 행렬은 <M x="sBA"/>로 쓸 수 있다. 따라서 둘째 명제는 주어진 rank에서 최적의 근사에 대한
                    Eckart &amp; Young(1936)의 정리이다. 셋째로, 이 layer는 token마다 <M x="z_t = W' x_t"/>를 계산하므로 chain rule에 의해 <M x="\delta_t = \partial \mathcal{L}/\partial z_t"/>일 때{" "}
                    <M x="G = \sum_{t=1}^{N} \delta_t x_t^{\top}"/>이다. 이는 rank가 1 이하인 행렬 <M x="N"/>개의 합이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The third claim alone does not justify a small rank, because a batch contains thousands of tokens. That a small rank is sufficient is an empirical statement about the task. Aghajanyan et al. (2020) support it with the
                observation that pretrained models can be fine-tuned within a random subspace of few dimensions. The second claim provides a test: the singular values of the update found by full fine-tuning show how much of it a rank <M x="r"/> can represent.
            </p>} ko={<p>
                한 batch에는 수천 개의 token이 있으므로 셋째 명제만으로는 작은 rank를 정당화할 수 없다. 작은 rank로 충분하다는 것은 task에 대한 경험적 사실이다. Aghajanyan et al.(2020)은 pretrained 모델이 차원이 낮은 무작위 subspace 안에서도 fine-tuning된다는 관찰로 이를
                뒷받침한다. 둘째 명제로 이를 확인할 수 있다. Full fine-tuning으로 얻은 update의 singular value를 보면 rank <M x="r"/>로 그 변화를 얼마나 나타낼 수 있는지 알 수 있다.
            </p>}/>
            <T en={<p>
                Since the frozen matrix needs no gradient, it can be stored with lower precision. QLoRA (Dettmers et al., 2023) quantizes <M x="W"/> to 4 bits and trains <M x="A"/> and <M x="B"/> in higher precision on top of it. The quantization of weights is treated on
                the page <PageLink slug="llm"/>.
            </p>} ko={<p>
                고정된 행렬에는 gradient가 필요 없으므로 낮은 정밀도로 저장할 수 있다. QLoRA(Dettmers et al., 2023)는 <M x="W"/>를 4-bit으로 quantize하고 그 위에서 <M x="A"/>와 <M x="B"/>를 더 높은 정밀도로 학습한다. Weight의 quantization은{" "}
                <PageLink slug="llm"/> 페이지에서 다룬다.
            </p>}/>

            <h2>Prefix Tuning</h2>
            <T en={<p>
                Prefix tuning (Li &amp; Liang, 2021) leaves all matrices unchanged and gives every attention layer <M x="m"/> additional trained pairs of a key and a value, which belong to no token. The mask permits all positions to read them.
            </p>} ko={<p>
                Prefix tuning(Li &amp; Liang, 2021)은 모든 행렬을 그대로 두고, attention layer마다 어떤 token에도 속하지 않는 key와 value의 쌍 <M x="m"/>개를 추가하여 학습한다. 모든 위치가 이를 읽을 수 있다.
            </p>}/>
            <Theorem title={t("effect of a prefix on one head", "prefix가 head 하나에 미치는 영향")}>
                <T en={<p>For a query <M x="q"/>, the output of a head with the prefix is</p>} ko={<p>Query <M x="q"/>에 대해, prefix가 있는 head의 출력은 다음과 같다.</p>}/>
                <Equation x="o' = (1 - \gamma)\, o + \gamma\, \sum_{j=1}^{m} b_j \hat v_j, \qquad \gamma = \frac{\sum_{j} e^{q \cdot \hat k_j / \sqrt{d}}}{\sum_{j} e^{q \cdot \hat k_j / \sqrt{d}} + \sum_{i} e^{q \cdot k_i / \sqrt{d}}}" terms={[
                    ["o", t("output of the head without the prefix", "prefix가 없을 때 head의 출력")],
                    ["\\hat k_j, \\hat v_j", t("new term: trained key and value j", "새로 추가된 항. 학습한 j번째 key와 value")],
                    ["k_i", t("key of token i, among the tokens that q may read", "q가 읽을 수 있는 token i의 key")],
                    ["b_j", t("softmax of the scores of the prefix alone", "prefix의 score만으로 계산한 softmax")],
                    ["\\gamma", t("new term: total attention weight of the prefix", "새로 추가된 항. Prefix에 주어진 attention weight의 합")],
                    ["d", t("dimension of the keys", "key의 차원")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="P"/> and <M x="K"/> be the two sums of exponentials, so <M x="\gamma = P/(P + K)"/>. The softmax over all scores gives prefix <M x="j"/> the weight{" "}
                    <M x="e^{q \cdot \hat k_j/\sqrt d}/(P + K) = \gamma\, b_j"/>, and token <M x="i"/> the weight <M x="e^{q \cdot k_i/\sqrt d}/(P + K) = (1 - \gamma)\, a_i"/>, where <M x="a_i"/> is its weight without the prefix. Summing the
                    weighted values gives the formula.
                </p>} ko={<p>
                    지수 함수의 두 합을 <M x="P"/>와 <M x="K"/>라 하면 <M x="\gamma = P/(P + K)"/>이다. 전체 score의 softmax에서 prefix <M x="j"/>의 weight는 <M x="e^{q \cdot \hat k_j/\sqrt d}/(P + K) = \gamma\, b_j"/>이고, token{" "}
                    <M x="i"/>의 weight는 prefix가 없을 때의 weight를 <M x="a_i"/>라 할 때 <M x="e^{q \cdot k_i/\sqrt d}/(P + K) = (1 - \gamma)\, a_i"/>이다. Value에 이 weight를 곱하여 더하면 위의 식을 얻는다.
                </p>}/>
            </Proof>
            <T en={<p>
                For example, if two tokens have the score 0 and a single prefix key has the score <M x="\log 2"/>, then <M x="\gamma = 2/(2 + 2) = 1/2"/>. The prefix can thus replace the output of a head by a trained vector or, for <M x="\gamma \to 0"/>, leave it
                unchanged, but it cannot change the relative weights of the tokens. The number of parameters is <M x="2 m d"/> per head and layer. As <M x="m"/> keys and values are stored in the cache for every sequence, the cost of inference grows. Prompt tuning
                (Lester et al., 2021) is a smaller variant that trains only <M x="m"/> vectors in front of the input embeddings.
            </p>} ko={<p>
                예를 들어 두 token의 score가 0이고 하나뿐인 prefix key의 score가 <M x="\log 2"/>이면 <M x="\gamma = 2/(2 + 2) = 1/2"/>이다. 즉 prefix는 head의 출력을 학습한 벡터로 대체하거나 <M x="\gamma \to 0"/>이 되어 그대로 둘 수 있지만, token 사이의
                상대적인 weight는 바꾸지 못한다. 파라미터는 layer의 head마다 <M x="2 m d"/>개이다. 모든 sequence의 cache에 key와 value <M x="m"/>개가 추가되므로 inference 비용이 늘어난다. Prompt tuning(Lester et al., 2021)은 입력 embedding 앞에 벡터{" "}
                <M x="m"/>개만 두고 학습하는 더 작은 방법이다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                The base model is the language model of the page <PageLink slug="llm"/> with 1.47 million parameters, which was trained on short stories (Eldan &amp; Li, 2023) and has never seen the template. The task is to write one sentence that contains three requested
                words and then to stop. For training, one sentence of 8 to 20 words was taken from each of 12,000 stories, and three of its less frequent words became the request. LoRA was applied to the query and value matrices of all 4 blocks, as in the paper, with{" "}
                <M x="\alpha = 8"/>.
            </p>} ko={<p>
                Base 모델은 짧은 이야기(Eldan &amp; Li, 2023)로 학습한 <PageLink slug="llm"/> 페이지의 language model이다. 파라미터는 147만 개이고 이 template을 본 적이 없다. Task는 요청한 단어 세 개가 들어간 문장 하나를 쓰고 끝내는 것이다. 이야기 12,000개에서 8~20단어의
                문장을 하나씩 뽑고, 그 문장의 비교적 드문 단어 세 개를 요청으로 삼아 학습 데이터를 만들었다. 논문과 같이 4개 block의 query 행렬과 value 행렬에 LoRA를 적용했고 <M x="\alpha = 8"/>이다.
            </p>}/>
            <LoraLab/>
            <table>
                <caption>{t("Table 1. Fine-tuning for one sentence with three requested words", "표 1. 요청한 단어 세 개로 문장 하나를 쓰는 fine-tuning")}</caption>
                <thead><tr><th>{t("trained part", "학습하는 부분")}</th><th>{t("parameters", "파라미터")}</th><th>{t("loss of the answer", "답의 loss")}</th><th>{t("requested words used", "사용한 요청 단어")}</th><th>{t("stopped", "끝맺은 답")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("none", "없음")}</th><td>0</td><td>4.14</td><td>0.089</td><td>0.003</td></tr>
                    <tr><th>LoRA, r = 1</th><td>2,240</td><td>2.17</td><td>0.186</td><td>1.000</td></tr>
                    <tr><th>LoRA, r = 2</th><td>4,480</td><td>2.12</td><td>0.228</td><td>0.998</td></tr>
                    <tr><th>LoRA, r = 4</th><td>8,960</td><td>2.10</td><td>0.264</td><td>1.000</td></tr>
                    <tr><th>LoRA, r = 8</th><td>17,920</td><td>2.06</td><td>0.308</td><td>1.000</td></tr>
                    <tr><th>{t("LoRA, r = 4, loss on the prompt too", "LoRA, r = 4, prompt도 loss에 포함")}</th><td>8,960</td><td>2.15</td><td>0.219</td><td>1.000</td></tr>
                    <tr><th>{t("prefix, m = 16", "prefix, m = 16")}</th><td>10,240</td><td>2.10</td><td>0.217</td><td>1.000</td></tr>
                    <tr><th>{t("all weights", "전체 weight")}</th><td>1,465,760</td><td>2.47</td><td>0.572</td><td>1.000</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "400 requests from stories that were not used for training. Loss in nats per token of the reference answers. Requested words used is the share of the 1,200 requested words that occur in the sampled answers, at temperature 0.7 and with at most 60 tokens. An answer counts as stopped if the end token occurs within this limit. One run each, 4,000 steps of Adam with 32 pairs. The learning rate is 0.005 for LoRA, 0.02 for the prefix and 0.0005 for all weights.",
                "학습에 사용하지 않은 이야기에서 만든 요청 400개. Loss는 기준 답의 token당 nat이다. 사용한 요청 단어는 temperature 0.7에서 최대 60 token으로 sampling한 답에 요청 단어 1,200개 중 몇 개가 나왔는지를 비율로 나타낸다. 이 길이 안에 종료 token이 나온 답을 끝맺은 답으로 센다. 각각 한 번 학습했고, Adam으로 쌍 32개씩 4,000 step이다. Learning rate는 LoRA 0.005, prefix 0.02, 전체 weight 0.0005이다.")}</p>
            <T en={<>
                <p>
                    The pretrained model continues with a story of its own and almost never stops within 60 tokens. A LoRA update of rank 1, 0.15% of the parameters, is sufficient to make it write one sentence and stop. The content of the request is harder. The share of
                    requested words rises with the rank to 0.308 at <M x="r = 8"/>, so most of the requested words are still missing. Including the prompt in the loss gives a higher loss of the answer and fewer requested words in this comparison. The prefix reaches the loss of
                    LoRA with <M x="r = 4"/> with a similar number of parameters, but it uses fewer of the requested words (0.217).
                </p>
                <p>
                    Training all weights uses the most requested words, 0.572, but has the highest loss of all trained models. Its mean loss over the last 100 training steps is 0.61, so it has overfitted the 12,000 sentences. Its update is not of low rank. For the
                    query matrix of the first block, the largest 8 of 160 singular values contain 32.6% of the squared update, and for the value matrix of the last block 8 of 80 contain 28.5%. By the theorem above, a rank of 8 cannot represent this update accurately. In this small
                    model, the low rank acts as a restriction that prevents overfitting and also limits how well the request is followed. The result of Hu et al. (2021), that small ranks match full fine-tuning, was obtained with models of 125 million parameters and more.
                </p>
            </>} ko={<>
                <p>
                    Pretrained 모델은 자기 이야기를 이어 쓰고 60 token 안에 끝내는 경우가 거의 없다. 전체 파라미터의 0.15%인 rank 1의 LoRA update만으로도 문장 하나를 쓰고 끝내게 된다. 요청의 내용을 따르는 것은 더 어렵다. 사용한 요청 단어의 비율은 rank가 커질수록 높아지지만{" "}
                    <M x="r = 8"/>에서 0.308이므로 요청 단어의 대부분은 여전히 빠진다. 이 비교에서 prompt를 loss에 포함하면 답의 loss는 커지고 사용한 요청 단어는 줄어든다. Prefix의 loss는 파라미터 수가 비슷한 <M x="r = 4"/>의 LoRA와 같지만, 요청 단어는 더 적게 쓴다(0.217).
                </p>
                <p>
                    전체 weight를 학습하면 요청 단어를 가장 많이 쓰지만(0.572), 학습한 모델 중 loss가 가장 크다. 마지막 100 step의 평균 학습 loss가 0.61이므로 문장 12,000개에 overfitting된 것이다. 이때의 update는 rank가 낮지 않다. 첫 block의 query 행렬에서는 singular value
                    160개 중 가장 큰 8개가 update 제곱합의 32.6%를, 마지막 block의 value 행렬에서는 80개 중 8개가 28.5%를 차지한다. 위의 정리에 의해 rank 8로는 이 update를 정확하게 나타낼 수 없다. 이 작은 모델에서 low rank는 overfitting을 막는 제약이면서 요청을 따르는
                    정도도 제한한다. 작은 rank로 full fine-tuning과 같은 성능을 얻는다는 Hu et al.(2021)의 결과는 파라미터가 1억 2,500만 개 이상인 모델에서 얻은 것이다.
                </p>
            </>}/>

            <Algorithm code={`def instruction_tune(W, pairs, r, α):
    freeze every weight of the model
    for each chosen matrix W:
        A ~ N(0, 1/d_in) (r × d_in);  B ← zeros(d_out × r)     # 1
    for each step:
        for (x, y) in a random batch:
            w ← tokens(template(x)) + tokens(y) + [end]
            input ← w[:-1];  target ← w[1:]
            target[: len(template(x)) - 1] ← ignore            # 2
        z ← W h + (α / r) · B (A h)   in each chosen layer     # 3
        L ← mean cross-entropy over the targets not ignored
        A, B ← adam(A, B, ∇L)
    for each chosen matrix: W ← W + (α / r) · B A              # 4
    return W`} steps={[
                {en: <>Only <M x="A"/> and <M x="B"/> need gradients and optimizer states. The gradient still passes through all blocks above the lowest trained matrix.</>,
                    ko: <>Gradient와 optimizer state는 <M x="A"/>와 <M x="B"/>에만 필요하다. 다만 gradient는 학습하는 행렬 가운데 가장 아래에 있는 것까지 모든 block을 지나간다.</>},
                {en: <>The mean runs over all answer tokens of the batch, so long answers have more weight than short ones. Averaging per answer first would give all pairs the same weight.</>,
                    ko: <>Batch에 있는 답의 모든 token에 대해 평균하므로 긴 답의 weight가 더 크다. 답마다 먼저 평균하면 모든 쌍의 weight가 같아진다.</>},
                {en: <>Computing <M x="B(Ah)"/> costs <M x="r(d_{\text{in}} + d_{\text{out}})"/> multiplications per token. The product <M x="BA"/> is never formed during training.</>,
                    ko: <><M x="B(Ah)"/>의 계산에는 token마다 곱셈 <M x="r(d_{\text{in}} + d_{\text{out}})"/>번이 필요하다. 학습 중에는 곱 <M x="BA"/>를 만들지 않는다.</>},
                {en: <>Merging rounds the sum to the precision of the stored weights. If one server provides many adapters for the same model, the factors are kept separate and step 3 is also used for inference.</>,
                    ko: <>합친 결과는 저장된 weight의 정밀도로 반올림된다. 한 서버가 같은 모델에 여러 adapter를 제공할 때에는 두 인자를 따로 두고 inference에서도 3번의 계산을 쓴다.</>},
            ]}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Imitation.</strong> The objective rewards the reference answers only. If they contain facts that the model does not know, it learns to state facts without support in its weights.</li>
                <li><strong>No guarantee for the constraint.</strong> The loss contains no term for the presence of the requested words. The use of a word is learned as a statistical dependence and can fail, as the measurements show.</li>
                <li><strong>Choice of the rank.</strong> A small rank restricts the update. A task that requires new knowledge or a new language can need more than a small rank, or the training of all weights.</li>
                <li><strong>Forgetting.</strong> After fine-tuning, the model is less accurate on data that no longer occur. The frozen matrix does not prevent this, because the sum <M x="W + sBA"/> is used for all inputs. The original model can, however, be restored by removing the
                    update.</li>
            </ul>} ko={<ul>
                <li><strong>모방 학습.</strong> 목적함수는 기준 답만을 높이 평가한다. 기준 답에 모델이 알지 못하는 사실이 있으면 모델은 근거 없이 사실을 말하는 것을 배운다.</li>
                <li><strong>조건에 대한 보장 없음.</strong> Loss에는 요청한 단어가 나왔는지를 나타내는 항이 없다. 단어의 사용은 통계적 의존 관계로 학습되며, 측정 결과와 같이 실패할 수 있다.</li>
                <li><strong>Rank의 선택.</strong> Rank가 작으면 update가 제한된다. 새로운 지식이나 새로운 언어가 필요한 task에는 더 큰 rank나 전체 weight의 학습이 필요할 수 있다.</li>
                <li><strong>Forgetting.</strong> Fine-tuning 뒤에는 학습 데이터에 더 이상 나오지 않는 종류의 글에서 정확도가 낮아진다. 모든 입력에 <M x="W + sBA"/>를 쓰므로 행렬을 고정하는 것으로는 이를 막지 못한다. 다만 update를 빼면 원래의 모델로 돌아갈 수 있다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/language/lora.py", code: python}, {path: "python/ai/language/train_lora.py", code: training},
                {path: "document/src/engine/lora.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>C. Eckart, G. Young, <a href="https://doi.org/10.1007/BF02288367">The Approximation of One Matrix by Another of Lower Rank</a>, Psychometrika, 1936.</li>
                <li>N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. de Laroussilhe, et al., <a href="https://arxiv.org/abs/1902.00751">Parameter-Efficient Transfer Learning for NLP</a>, ICML, 2019.</li>
                <li>A. Aghajanyan, L. Zettlemoyer, S. Gupta, <a href="https://arxiv.org/abs/2012.13255">Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning</a>, 2020.</li>
                <li>X. L. Li, P. Liang, <a href="https://arxiv.org/abs/2101.00190">Prefix-Tuning: Optimizing Continuous Prompts for Generation</a>, ACL, 2021.</li>
                <li>B. Lester, R. Al-Rfou, N. Constant, <a href="https://arxiv.org/abs/2104.08691">The Power of Scale for Parameter-Efficient Prompt Tuning</a>, EMNLP, 2021.</li>
                <li>E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, et al., <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models</a>, 2021.</li>
                <li>J. Wei, M. Bosma, V. Y. Zhao, K. Guu, A. W. Yu, et al., <a href="https://arxiv.org/abs/2109.01652">Finetuned Language Models Are Zero-Shot Learners</a>, 2021.</li>
                <li>L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. L. Wainwright, et al., <a href="https://arxiv.org/abs/2203.02155">Training Language Models to Follow Instructions with Human Feedback</a>, 2022.</li>
                <li>Y. Wang, Y. Kordi, S. Mishra, A. Liu, N. A. Smith, et al., <a href="https://arxiv.org/abs/2212.10560">Self-Instruct: Aligning Language Models with Self-Generated Instructions</a>, 2022.</li>
                <li>T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer, <a href="https://arxiv.org/abs/2305.14314">QLoRA: Efficient Finetuning of Quantized LLMs</a>, 2023.</li>
                <li>D. Kalajdzievski, <a href="https://arxiv.org/abs/2312.03732">A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA</a>, 2023.</li>
                <li>R. Eldan, Y. Li, <a href="https://arxiv.org/abs/2305.07759">TinyStories: How Small Can Language Models Be and Still Speak Coherent English?</a>, 2023.</li>
            </ul>
        </>
    )
}

export default InstructionTuning
