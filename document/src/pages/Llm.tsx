import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import LlmLab from "../views/LlmLab"
import python from "../../../python/ai/language/llm.py?raw"
import tokenizer from "../../../python/ai/language/bpe.py?raw"
import typescript from "../engine/llm.ts?raw"

const RL = "https://robotics-study.github.io/reinforce_learning_basic/algo"

const Llm = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A large language model (LLM) is a decoder-only transformer trained to predict the next token on a large corpus, and then adapted
                to follow instructions. Its architecture differs from the transformer of the previous page in a few components: subword tokens,
                rotary position embeddings, RMS normalisation, grouped-query attention and a gated feed-forward network. This page describes these
                components using a model of 1.47 million parameters that contains all of them, and then discusses scaling laws, decoding and
                post-training.
            </p>} ko={<p>
                LLM(large language model)은 대규모 corpus에서 다음 token을 예측하도록 학습한 뒤, instruction을 따르도록 추가로 학습한 decoder-only
                transformer이다. 앞 페이지의 transformer와 구조가 다른 부분은 몇 가지 구성 요소뿐이다. Subword token, rotary position embedding,
                RMS normalization, grouped-query attention, gate가 있는 feed-forward network가 그것이다. 이 페이지에서는 이 요소를 모두 갖춘
                파라미터 147만 개의 모델로 각 요소를 설명하고, scaling law, decoding, post-training을 다룬다.
            </p>}/>

            <h2>{t("Tokenization", "Tokenization")}</h2>
            <T en={<p>
                Characters as tokens make sequences long, and words as tokens leave rare words outside the vocabulary. Byte-pair encoding (BPE)
                builds a vocabulary between the two (Sennrich et al., 2016). It starts from single characters and repeatedly adds the most frequent
                pair of adjacent symbols as a new symbol:
            </p>} ko={<p>
                글자를 token으로 쓰면 sequence가 길어지고, 단어를 token으로 쓰면 드문 단어가 vocabulary 밖에 남는다. Byte-pair
                encoding(BPE)은 그 중간의 vocabulary를 만든다(Sennrich et al., 2016). 글자 하나씩에서 시작하여, 인접한 두 기호 중 가장 자주 나오는
                쌍을 새 기호로 추가하는 과정을 반복한다.
            </p>}/>
            <Equation x="(a^*, b^*) = \arg\max_{(a, b)} \operatorname{count}(a\,b), \qquad \mathcal{V} \leftarrow \mathcal{V} \cup \{a^* b^*\}" terms={[
                ["a, b", t("two symbols that are adjacent within a word", "한 단어 안에서 인접한 두 기호")],
                ["\\operatorname{count}", t("number of occurrences in the training text", "학습 글에서 나타난 횟수")],
                ["\\mathcal{V}", t("vocabulary, initially the 96 printable characters and the end-of-text token", "vocabulary. 처음에는 출력 가능한 글자 96개와 end-of-text token")],
            ]}/>
            <T en={<p>
                Merges are learned on the training portion only and stop when the vocabulary reaches 2,048 entries. A new text is
                encoded by applying the merges in the order in which they were learned. On the held-out text a token covers 3.64
                characters on average, so the context of 256 tokens corresponds to about 930 characters, compared with 160 characters
                on the previous page. Frequent words such as “ the” become single tokens, and rare names are split into several
                subword units.
            </p>} ko={<p>
                Merge는 training split에서만 학습하고, vocabulary가 2,048개가 되면 멈춘다. 새로운 글은 merge를 학습한 순서대로 적용하여 encoding한다. 학습에
                사용하지 않은 글에서 token 하나는 평균 3.64글자에 해당한다. 따라서 256 token의 context는 약 930글자로, 앞 페이지의 160글자보다 길다. “ the”처럼 자주
                나오는 단어는 token 하나가 되고, 드문 이름은 여러 subword unit으로 나뉜다.
            </p>}/>

            <h2>{t("Rotary Position Embedding", "Rotary position embedding")}</h2>
            <T en={<p>
                Instead of adding a position vector to the input, the rotary position embedding (RoPE) rotates queries and keys by angles
                proportional to their position (Su et al., 2021). The components are grouped into pairs, and pair <M x="i"/> at position{" "}
                <M x="m"/> is rotated by the angle <M x="m\theta_i"/>:
            </p>} ko={<p>
                Rotary position embedding(RoPE)은 위치 벡터를 입력에 더하는 대신, query와 key를 위치에 비례하는 각도로 회전시킨다(Su et al.,
                2021). 성분을 두 개씩 짝지어, 위치 <M x="m"/>에서 <M x="i"/>번째 쌍을 각도 <M x="m\theta_i"/>만큼 회전한다.
            </p>}/>
            <Equation x="R_m \begin{pmatrix} x_i \\ x_{i + d_h/2} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x_i \\ x_{i + d_h/2} \end{pmatrix}, \qquad \theta_i = 10000^{-2i/d_h}" terms={[
                ["R_m", t("new term: rotation applied at position m", "새로 추가된 항. 위치 m에서 적용하는 회전")],
                ["x_i", t("i-th component of a query or key", "query나 key의 i번째 성분")],
                ["d_h", t("dimension of a head, 40 on this page", "head의 차원. 이 페이지에서는 40")],
                ["\\theta_i", t("angular frequency of pair i; low pairs rotate fast and high pairs slowly", "i번째 쌍의 angular frequency. 앞쪽 쌍은 빠르게, 뒤쪽 쌍은 느리게 회전한다")],
            ]}/>
            <T en={<p>
                Rotations preserve inner products and satisfy <M x="R_m^{\top} R_n = R_{n-m}"/>. Hence
            </p>} ko={<p>
                회전은 내적을 보존하며 <M x="R_m^{\top} R_n = R_{n-m}"/>을 만족한다. 따라서 다음이 성립한다.
            </p>}/>
            <Equation x="(R_m q)^{\top} (R_n k) = q^{\top} R_m^{\top} R_n\, k = q^{\top} R_{n-m}\, k" terms={[
                ["q, k", t("query at position m and key at position n, before rotation", "회전 전의 위치 m의 query와 위치 n의 key")],
                ["n - m", t("offset between the two positions", "두 위치 사이의 거리")],
            ]}/>
            <T en={<p>
                The attention score depends on the positions only through their offset. No parameters are learned for positions, and the
                rotation is defined for any position, although a model generalises poorly to offsets that it has not seen during training.
            </p>} ko={<p>
                Attention score는 두 위치의 거리를 통해서만 위치에 의존한다. 위치에 대해 학습하는 파라미터가 없고 회전은 모든 위치에서 정의된다. 다만 학습에 나오지 않은 거리에는 모델이
                잘 일반화되지 않는다.
            </p>}/>

            <h2>{t("Normalisation, Attention and Feed-Forward Network", "Normalization, attention, feed-forward network")}</h2>
            <Equation x="\begin{aligned} \operatorname{RMSNorm}(x) &= g \odot \frac{x}{\sqrt{\frac{1}{d} \sum_i x_i^2 + \epsilon}} \\ \operatorname{SwiGLU}(x) &= W_{\text{down}} \big( \operatorname{SiLU}(W_{\text{gate}}\, x) \odot W_{\text{up}}\, x \big), \qquad \operatorname{SiLU}(z) = \frac{z}{1 + e^{-z}} \end{aligned}" terms={[
                ["x", t("vector of one position, dimension d = 160", "한 위치의 벡터. 차원 d = 160")],
                ["g", t("learned gain", "학습되는 gain")],
                ["\\epsilon", t("small constant, 10⁻⁵", "작은 상수. 10⁻⁵")],
                ["W_{\\text{gate}}, W_{\\text{up}}", t("new term: two projections to 432 hidden units", "새로 추가된 항. hidden unit 432개로 가는 두 projection")],
                ["W_{\\text{down}}", t("projection back to dimension d", "차원 d로 돌아오는 projection")],
                ["\\odot", t("element-wise product", "element-wise product")],
            ]}/>
            <T en={<ul>
                <li><strong>RMSNorm</strong> (Zhang &amp; Sennrich, 2019) omits the subtraction of the mean and the bias of layer normalisation.
                    It is cheaper and performs comparably.</li>
                <li><strong>SwiGLU</strong> (Shazeer, 2020). One projection, after SiLU, scales the other component by component. With three
                    matrices instead of two, the hidden dimension is reduced to about <M x="\tfrac{8}{3} d"/> to keep the number of parameters
                    approximately constant.</li>
                <li><strong>Grouped-query attention</strong> (Ainslie et al., 2023). Several query heads share one key head and one value head.
                    The model on this page has four query heads and two key-value heads.</li>
                <li><strong>Tied embeddings.</strong> The token embedding matrix also computes the output scores, <M x="z = E\, \operatorname{RMSNorm}(x)"/>.
                    This saves 327,680 parameters, 22% of the model.</li>
            </ul>} ko={<ul>
                <li><strong>RMSNorm</strong>(Zhang &amp; Sennrich, 2019)은 layer normalization에서 평균을 빼는 과정과 bias를 생략한다. 계산이 더
                    적고 성능은 비슷하다.</li>
                <li><strong>SwiGLU</strong>(Shazeer, 2020). SiLU를 거친 projection 하나가 다른 projection을 성분별로 조절한다. 행렬이 두 개에서
                    세 개로 늘어나므로, 파라미터 수를 비슷하게 유지하기 위해 hidden dimension을 약 <M x="\tfrac{8}{3} d"/>로 줄인다.</li>
                <li><strong>Grouped-query attention</strong>(Ainslie et al., 2023). 여러 query head가 key head 하나와 value head 하나를 함께 쓴다.
                    이 페이지의 모델은 query head가 네 개, key-value head가 두 개이다.</li>
                <li><strong>Tied embedding.</strong> Token embedding 행렬로 출력 score도 계산한다.
                즉 <M x="z = E\, \operatorname{RMSNorm}(x)"/>이다.
                    이로써 모델의 22%인 파라미터 327,680개를 줄인다.</li>
            </ul>}/>

            <h2>{t("Pretraining and Scaling Laws", "Pretraining과 scaling law")}</h2>
            <T en={<p>
                Pretraining minimises the average negative log-likelihood of each token given the preceding tokens. For large models the loss
                after training follows an empirical law in the number of parameters <M x="N"/> and the number of training tokens <M x="D"/>
                (Kaplan et al., 2020). Hoffmann et al. (2022) fitted
            </p>} ko={<p>
                Pretraining은 앞선 token이 주어졌을 때 각 token의 negative log-likelihood 평균을 최소화한다. 큰 모델에서는 학습 후의 loss가 파라미터
                수 <M x="N"/>과 학습 token 수 <M x="D"/>에 대한 경험 법칙을 따른다(Kaplan et al., 2020). Hoffmann et al.(2022)은 다음 식을 추정했다.
            </p>}/>
            <Equation x="L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}, \qquad E = 1.69,\; A = 406.4,\; B = 410.7,\; \alpha = 0.34,\; \beta = 0.28" terms={[
                ["L", t("loss in nats per token on their corpus", "해당 논문의 corpus에서 token당 loss(nat)")],
                ["N", t("number of parameters", "파라미터 수")],
                ["D", t("number of training tokens", "학습 token 수")],
                ["E", t("irreducible loss of the data", "데이터의 irreducible loss")],
                ["A, B, \\alpha, \\beta", t("fitted constants", "추정한 상수")],
            ]}/>
            <T en={<p>
                With training compute <M x="C \approx 6ND"/> fixed, minimising this expression gives{" "}
                <M x="N^\star \propto C^{\beta/(\alpha+\beta)} = C^{0.45}"/> and <M x="D^\star \propto C^{\alpha/(\alpha+\beta)} = C^{0.55}"/>, so model
                size and data should grow at similar rates. With the rounded constants above, the minimum lies at 44 tokens per parameter for
                10⁹ parameters and at 109 for 7 × 10¹⁰. The commonly quoted ratio of 20 is that of Chinchilla itself, which has 70 billion
                parameters and was trained on 1.4 trillion tokens. The constants depend on the corpus and tokenizer and do not apply to the model on this page, which was trained on
                81.9 million tokens with 1.47 million parameters, a ratio of 56.
            </p>} ko={<p>
                학습 계산량 <M x="C \approx 6ND"/>를 고정하고 이 식을 최소화하면 <M x="N^\star \propto C^{\beta/(\alpha+\beta)} = C^{0.45}"/>,{" "}
                <M x="D^\star \propto C^{\alpha/(\alpha+\beta)} = C^{0.55}"/>이다. 즉 모델 크기와 데이터를 비슷한 비율로 늘려야 한다. 위의 반올림한 상수를
                쓰면 최소점은 파라미터 10⁹개에서 파라미터당 44 token, 7 × 10¹⁰개에서 109 token이다. 흔히 인용하는 20은 Chinchilla의 비율이며,
                이 모델은 파라미터 700억 개로 1.4조 token을 학습했다. 이 상수는 corpus와
                tokenizer에 따라 달라지므로 이 페이지의 모델에는 적용되지 않는다. 이 페이지의 모델은 파라미터 147만 개로 8,190만 token을 학습했으며, 비율은 56이다.
            </p>}/>

            <h2>Decoding</h2>
            <T en={<p>
                Generation repeatedly samples a token from the predicted distribution and appends it to the input. Temperature <M x="\tau"/>{" "}
                divides the scores before the softmax. Top-p (nucleus) sampling keeps the smallest set of tokens whose probabilities sum to at
                least <M x="p"/> and renormalises (Holtzman et al., 2019):
            </p>} ko={<p>
                생성은 예측한 분포에서 token 하나를 sampling하여 입력 뒤에 붙이는 과정을 반복한다. Temperature <M x="\tau"/>는 softmax 이전의 score를
                나눈다. Top-p(nucleus) sampling은 확률의 합이 <M x="p"/> 이상이 되는 가장 작은 token 집합만 남기고 renormalize한다(Holtzman et
                al., 2019).
            </p>}/>
            <Equation x="V_p = \min \Big\{ V' \subseteq \mathcal{V} : \sum_{w \in V'} P(w \mid w_{<t}) \ge p \Big\}, \qquad P_p(w) \propto P(w \mid w_{<t})\, [\, w \in V_p \,]" terms={[
                ["P(w \\mid w_{<t})", t("predicted probability of token w after temperature", "temperature를 적용한 token w의 예측 확률")],
                ["V_p", t("nucleus: the most probable tokens that together reach p", "nucleus. 합이 p에 이르는 확률이 큰 token들")],
                ["p", t("threshold between 0 and 1", "0과 1 사이의 기준값")],
                ["[\\cdot]", t("1 if the condition holds, otherwise 0", "조건이 성립하면 1, 아니면 0")],
            ]}/>
            <T en={<p>
                Since a position never attends to later ones, the keys and values of earlier tokens do not change during generation. They are
                stored in a key-value cache, and each new token requires the computation of one position only. The cache holds{" "}
                <M x="2 L n g d_h"/> numbers for <M x="L"/> blocks, <M x="n"/> tokens and <M x="g"/> key-value heads, so grouped-query attention
                with <M x="g = 2"/> instead of <M x="4"/> halves it. The demo uses this cache.
            </p>} ko={<p>
                각 위치는 이후의 위치를 참조하지 않으므로, 생성하는 동안 앞선 token의 key와 value는 바뀌지 않는다. 이를 key-value cache에
                저장하면 새 token마다 한 위치만 계산하면 된다. Block이 <M x="L"/>개, token이 <M x="n"/>개, key-value head가 <M x="g"/>개일 때
                cache에는 <M x="2 L n g d_h"/>개의 수가 저장된다. 따라서 <M x="g"/>를 4 대신 2로 두는 grouped-query attention은 cache를 절반으로
                줄인다. Demo도 이 cache를 사용한다.
            </p>}/>

            <Algorithm code={`def llm(w₁, …, wₙ):
    X ← token embeddings                           # 1
    for each block:
        Q, K, V ← projections of RMSNorm(X)
        rotate row t of Q and K by the angles t θᵢ   # 2
        repeat every head of K and V for its group   # 3
        X ← X + concat(softmax(Q Kᵀ / √d_h + M) V) W_o
        X ← X + SwiGLU(RMSNorm(X))                 # 4
    return RMSNorm(X) Eᵀ                           # 5`} steps={[
                {
                    en: "The input consists of subword tokens. No position embedding is added.",
                    ko: "입력은 subword token이다. Position embedding은 더하지 않는다.",
                },
                {
                    en: "After the rotation the scores depend on relative positions only.",
                    ko: "회전 후의 score는 상대 위치에만 의존한다.",
                },
                {
                    en: "In grouped-query attention several query heads share one key head and one value head, which reduces the KV cache.",
                    ko: "Grouped-query attention에서는 여러 query head가 key head와 value head 하나를 공유하므로 KV cache가 작아진다.",
                },
                {
                    en: "The feed-forward network has a multiplicative gate.",
                    ko: "Feed-forward network에 곱셈 gate가 있다.",
                },
                {
                    en: "The embedding matrix E is also the output matrix (weight tying).",
                    ko: "Embedding matrix E를 output matrix로도 쓴다(weight tying).",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                The model has four blocks of width 160 and was pretrained on the same stories as the previous pages. Figure 1 shows one block for
                the last twelve tokens. Selecting an entry of a head displays the computation of its weight.
            </p>} ko={<p>
                모델은 width가 160인 block 네 개로 이루어지며, 앞 페이지들과 같은 이야기 corpus로 pretraining했다. 그림 1은 마지막 12개 token에 대한 block
                하나를 나타낸다. Head의 한 칸을 선택하면 weight의 계산식이 표시된다.
            </p>}/>
            <LlmLab/>

            <h2>{t("Results and Quantisation", "결과와 quantization")}</h2>
            <T en={<p>
                The model was trained for 5,000 steps with batches of 64 windows of 256 tokens. Table 1 reports the loss on 200 random windows of
                held-out text. For comparison with the character-level models, the loss per token is divided by the average number of characters
                per token. The browser loads the matrices in int8 with one scale per row (the largest magnitude of a row maps to 127), which
                reduces the file to a quarter.
            </p>} ko={<p>
                모델은 256 token 구간 64개로 이루어진 batch로 5,000 step 학습했다. 표 1은 학습에 사용하지 않은 글에서 무작위로 고른 구간 200개에 대한 loss이다. 글자
                단위 모델과 비교하기 위해 token당 loss를 token당 평균 글자 수로 나누었다. 브라우저는 행렬을 행마다 scale 하나를 갖는 int8(행의 최대 절댓값이 127에 대응)로
                받으며, 이로써 파일 크기가 4분의 1로 줄어든다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Held-out loss of the language model", "표 1. 학습에 사용하지 않은 글에서 language model의 loss")}</caption>
                <thead><tr><th>{t("weights", "weight")}</th><th>{t("file size", "파일 크기")}</th><th>{t("nats per token", "token당 nat")}</th><th>{t("nats per character", "글자당 nat")}</th></tr></thead>
                <tbody>
                    <tr><th>float32</th><td>5.89 MB</td><td>1.8380</td><td>0.5049</td></tr>
                    <tr><th>int8</th><td>1.53 MB</td><td>1.8386</td><td>0.5051</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Storing the matrices in int8 increases the loss by 0.0006 nats per token, or 0.03%. The loss per character, 0.505, is
                lower than the 0.821 of the character-level transformer, but the two models differ in more than the tokenizer. The
                language model has 4.1 times as many parameters, was trained on about 298 million characters instead of 123 million,
                and uses a longer context. The character-level models were also trained on lower-cased text without digits, whereas
                this model predicts capital letters and digits as well. The difference therefore cannot be attributed to subword
                tokens alone.
            </p>} ko={<p>
                행렬을 int8로 저장하면 loss는 token당 0.0006 nat, 즉 0.03% 증가한다. 글자당 loss 0.505는 글자 단위 transformer의 0.821보다 작지만, 두
                모델은 tokenizer 외에도 여러 점이 다르다. Language model의 파라미터 수는 4.1배이고, 학습에 쓴 글자는 1억 2,300만 개 대신 약 2억 9,800만 개이며,
                더 긴 context를 쓴다. 또한 글자 단위 모델은 소문자로 바꾸고 숫자를 뺀 글로 학습했지만, 이 모델은 대문자와 숫자까지 예측한다. 따라서 이 차이를 subword token만의
                효과로 볼 수 없다.
            </p>}/>

            <h2>Post-Training</h2>
            <T en={<p>
                A pretrained model continues text and does not answer requests. Instruction-following models are obtained in further stages.
            </p>} ko={<p>
                Pretraining만 한 모델은 글을 이어 쓸 뿐 요청에 답하지는 않는다. Instruction을 따르는 모델은 추가 단계를 거쳐 얻는다.
            </p>}/>
            <T en={<ol>
                <li><strong>Supervised fine-tuning.</strong> Training continues with the same objective on pairs of instructions and answers
                    written by people.</li>
                <li><strong>Learning from human feedback.</strong> RLHF trains a reward model on comparisons of answers and optimises
                the language
                    model against it with reinforcement learning (Ouyang et al., 2022). DPO optimises the same objective directly on the
                    comparisons without a separate reward model (Rafailov et al., 2023). Both are derived on the{" "}
                    <a href={`${RL}/rlhf`}>RLHF</a> and <a href={`${RL}/dpo`}>DPO</a> pages of the reinforcement learning notes.</li>
                <li><strong>Rule-based rewards.</strong> For problems whose answers can be checked automatically, such as mathematics
                and code,
                    the reward is given by the check, and long reasoning can emerge from reinforcement learning (DeepSeek-AI, 2025). See the{" "}
                    <a href={`${RL}/grpo`}>GRPO</a> page.</li>
                <li><strong>Parameter-efficient fine-tuning.</strong> LoRA freezes the weights and learns a low-rank update{" "}
                    <M x="W + BA"/> for selected matrices (Hu et al., 2021).</li>
            </ol>} ko={<ol>
                <li><strong>Supervised fine-tuning.</strong> 사람이 작성한 instruction과 답의 쌍으로 같은 목적 함수의 학습을 계속한다.</li>
                <li><strong>Learning from human feedback.</strong> RLHF는 답의 비교로 reward model을 학습하고, 이 reward에 대해 강화학습으로 language model을
                    최적화한다(Ouyang et al., 2022). DPO는 별도의 reward model 없이 비교 데이터로 같은 목적 함수를 직접 최적화한다(Rafailov et
                    al., 2023). 두 방법의 유도는 강화학습 노트의 <a href={`${RL}/rlhf?lang=ko`}>RLHF</a>, <a href={`${RL}/dpo?lang=ko`}>DPO</a>{" "}
                    페이지에 있다.</li>
                <li><strong>Rule-based reward.</strong> 수학이나 코드처럼 답을 자동으로 확인할 수 있는 문제에서는 확인 결과를 reward로 쓰며,
                    강화학습 과정에서 긴 reasoning이 나타날 수 있다(DeepSeek-AI, 2025). <a href={`${RL}/grpo?lang=ko`}>GRPO</a> 페이지를 참고한다.</li>
                <li><strong>Parameter-efficient fine-tuning.</strong> LoRA는 기존 weight를 고정하고, 선택한 행렬에 대해 low-rank update{" "}
                    <M x="W + BA"/>만 학습한다(Hu et al., 2021).</li>
            </ol>}/>
            <T en={<p>
                The model on this page has only been pretrained. Mixture-of-experts layers, which activate a subset of the feed-forward networks
                for each token (Fedus et al., 2021), are another common component and are not used here.
            </p>} ko={<p>
                이 페이지의 모델은 pretraining만 거쳤다. Token마다 feed-forward network의 일부만 사용하는 mixture-of-experts layer(Fedus et
                al., 2021)도 널리 쓰이는 구성 요소이지만 여기서는 사용하지 않았다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                A model of this size writes grammatical short stories but does not retain facts or follow instructions. The cost of
                attention still grows quadratically with the context, and the key-value cache grows linearly. The input of the model
                is also limited to text. The next page extends the input to images.
            </p>} ko={<p>
                이 크기의 모델은 문법에 맞는 짧은 이야기를 쓰지만 사실을 기억하거나 instruction을 따르지는 못한다. Attention의 계산량은 여전히 context 길이의 제곱에 비례하고,
                key-value cache는 길이에 비례하여 커진다. 또한 이 모델의 입력은 글뿐이다. 다음 페이지에서는 입력을 이미지로 확장한다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/language/llm.py", code: python}, {path: "python/ai/language/bpe.py", code: tokenizer},
                {path: "document/src/engine/llm.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>R. Sennrich, B. Haddow, A. Birch, <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units</a>, 2016.</li>
                <li>J. Su et al., <a href="https://arxiv.org/abs/2104.09864">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>, 2021.</li>
                <li>B. Zhang, R. Sennrich, <a href="https://arxiv.org/abs/1910.07467">Root Mean Square Layer Normalization</a>, 2019.</li>
                <li>N. Shazeer, <a href="https://arxiv.org/abs/2002.05202">GLU Variants Improve Transformer</a>, 2020.</li>
                <li>J. Ainslie et al., <a href="https://arxiv.org/abs/2305.13245">GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints</a>, 2023.</li>
                <li>J. Kaplan et al., <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>, 2020.</li>
                <li>J. Hoffmann et al., <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a>, 2022.</li>
                <li>A. Holtzman et al., <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, 2019.</li>
                <li>L. Ouyang et al., <a href="https://arxiv.org/abs/2203.02155">Training Language Models to Follow Instructions with Human Feedback</a>, 2022.</li>
                <li>R. Rafailov et al., <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization: Your Language Model is Secretly a Reward Model</a>, 2023.</li>
                <li>DeepSeek-AI, <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a>, 2025.</li>
                <li>E. J. Hu et al., <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models</a>, 2021.</li>
                <li>W. Fedus, B. Zoph, N. Shazeer, <a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>, 2021.</li>
                <li>R. Eldan, Y. Li, <a href="https://arxiv.org/abs/2305.07759">TinyStories: How Small Can Language Models Be and Still Speak Coherent English?</a>, 2023.</li>
            </ul>
        </>
    )
}

export default Llm
