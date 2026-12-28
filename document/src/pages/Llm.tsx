import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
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

            <h2>{t("Problem Statement and Perplexity", "문제 정의와 perplexity")}</h2>
            <T en={<p>
                A language model assigns a probability to every token sequence. The chain rule of probability writes this probability as a product
                of next-token distributions without any approximation, so it suffices to learn a function that returns the distribution of the next
                token. The training loss is the average negative log-likelihood of the corpus:
            </p>} ko={<p>
                Language model은 모든 token sequence에 확률을 부여한다. 확률의 chain rule을 쓰면 이 확률은 근사 없이 다음 token 분포의 곱으로 나타난다. 따라서 다음
                token의 분포를 출력하는 함수를 학습하면 충분하다. 학습 loss는 corpus의 negative log-likelihood 평균이다.
            </p>}/>
            <Equation x="p_\theta(w_{1:T}) = \prod_{t=1}^{T} p_\theta(w_t \mid w_{<t}), \qquad \mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(w_t \mid w_{<t}), \qquad \operatorname{PPL} = e^{\mathcal{L}}" terms={[
                ["w_{1:T}", t("token sequence of length T", "길이 T의 token sequence")],
                ["w_{<t}", t("tokens before position t", "위치 t보다 앞의 token")],
                ["p_\\theta", t("distribution of the model with parameters θ", "파라미터 θ를 갖는 모델의 분포")],
                ["\\mathcal{L}", t("loss in nats per token", "token당 loss(nat)")],
                ["\\operatorname{PPL}", t("new term: perplexity", "새로 추가된 항. perplexity")],
            ]}/>
            <T en={<p>
                The expected loss decomposes into the entropy of the data and the Kullback-Leibler divergence between data and model:{" "}
                <M x="\mathbb{E}_{w \sim p}[-\log p_\theta(w)] = H(p) + \operatorname{KL}(p \,\|\, p_\theta)"/>. The divergence is non-negative and zero only
                for <M x="p_\theta = p"/>. Minimising the loss therefore fits the data distribution, and the loss cannot fall below the entropy of the
                text. A model that assigns probability <M x="1/K"/> to each of <M x="K"/> tokens has perplexity <M x="K"/>, so perplexity can be read as
                the size of a uniform choice with the same loss. The model on this page has a held-out loss of 1.838 nats per token (Table 1) and
                hence a perplexity of 6.28, compared with 2,048 for a uniform guess. Perplexities of models with different tokenizers are not comparable,
                because a longer token contains more information. The loss per character is used for this comparison below.
            </p>} ko={<p>
                Loss의 기댓값은 데이터의 entropy와, 데이터 분포와 모델 분포 사이의 Kullback-Leibler divergence의 합으로 나뉜다. 즉{" "}
                <M x="\mathbb{E}_{w \sim p}[-\log p_\theta(w)] = H(p) + \operatorname{KL}(p \,\|\, p_\theta)"/>이다. Divergence는 음이 아니며{" "}
                <M x="p_\theta = p"/>일 때만 0이다. 따라서 loss를 최소화하면 모델이 데이터 분포에 가까워지고, loss는 글의 entropy보다 작아질 수 없다. Token <M x="K"/>개에
                각각 확률 <M x="1/K"/>을 부여하는 모델의 perplexity는 <M x="K"/>이다. 그러므로 perplexity는 loss가 같은 균등 선택의 후보 수로 해석할 수 있다. 이 페이지의 모델은 학습에
                사용하지 않은 글에서 token당 loss가 1.838 nat(표 1)이고 perplexity는 6.28이다. 균등하게 추측하면 2,048이다. Token이 길수록 담는 정보가 많으므로
                tokenizer가 다른 모델의 perplexity는 서로 비교할 수 없다. 아래에서는 이 비교에 글자당 loss를 쓴다.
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

            <Example title={t("BPE by hand", "손으로 계산하는 BPE")}>
                <T en={<p>
                    The training text contains “arm” five times, “art” four times and “farm” twice. The initial symbols are a, f, m, r, t.
                </p>} ko={<p>
                    학습 글에 “arm”이 다섯 번, “art”가 네 번, “farm”이 두 번 나온다. 처음 기호는 a, f, m, r, t이다.
                </p>}/>
                <table>
                    <thead><tr><th>{t("step", "단계")}</th><th>{t("words", "단어")}</th><th>{t("pair counts", "쌍의 횟수")}</th><th>merge</th></tr></thead>
                    <tbody>
                        <tr><th>1</th><td>a·r·m, a·r·t, f·a·r·m</td><td>ar 11, rm 7, rt 4, fa 2</td><td>a + r</td></tr>
                        <tr><th>2</th><td>ar·m, ar·t, f·ar·m</td><td>ar·m 7, ar·t 4, f·ar 2</td><td>ar + m</td></tr>
                        <tr><th>3</th><td>arm, ar·t, f·arm</td><td>ar·t 4, f·arm 2</td><td>ar + t</td></tr>
                        <tr><th>4</th><td>arm, art, f·arm</td><td>f·arm 2</td><td>f + arm</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    The vocabulary is now a, f, m, r, t, ar, arm, art, farm. The new word “farmart” is encoded by applying the merges in the
                    order 1 to 4. Merge 1 gives f·ar·m·ar·t, merge 2 gives f·arm·ar·t, merge 3 gives f·arm·art, and merge 4 gives farm·art. A word
                    that never occurred in training is thus represented by known units, and any text over the initial symbols can be encoded.
                </p>} ko={<p>
                    이제 vocabulary는 a, f, m, r, t, ar, arm, art, farm이다. 새 단어 “farmart”는 merge를 학습한 순서대로 적용하여 encoding한다. Merge 1을 적용하면
                    f·ar·m·ar·t, merge 2는 f·arm·ar·t, merge 3은 f·arm·art, merge 4는 farm·art가 된다. 이처럼 학습에 나오지 않은 단어도 이미 있는 단위로 표현되며, 처음 기호로
                    이루어진 글은 모두 encoding할 수 있다.
                </p>}/>
            </Example>
            <T en={<p>
                Merges are restricted to pairs inside a word, so counting can be done on the list of distinct words with their frequencies. The
                tokenizer also determines what the model can observe. A model that receives “farm” as one token has no direct access to its
                letters, and the splitting of numbers depends on the merges.
            </p>} ko={<p>
                Merge는 단어 안의 쌍에만 적용하므로, 서로 다른 단어와 그 빈도의 목록에서 횟수를 셀 수 있다. Tokenizer는 모델이 관찰할 수 있는 정보도 결정한다. “farm”을 token 하나로 받는
                모델은 그 글자들을 직접 볼 수 없으며, 숫자가 나뉘는 방식도 merge에 따라 달라진다.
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
                Rotations satisfy <M x="R_m^{\top} R_n = R_{n-m}"/>, as proved on the transformer page. Hence
            </p>} ko={<p>
                Transformer 페이지에서 증명했듯이 회전은 <M x="R_m^{\top} R_n = R_{n-m}"/>을 만족한다. 따라서 다음이 성립한다.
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
            <T en={<p>
                As an example, take one pair with <M x="\theta = 0.5"/>, <M x="q = (1, 0)"/> and <M x="k = (0.6, 0.8)"/>. For positions 2 and 1 the
                offset is −1, and the score is <M x="0.6\cos 0.5 + 0.8 \sin 0.5 = 0.910"/>. Positions 9 and 8 give the same value, and positions 2 and 5
                give <M x="0.6 \cos 1.5 - 0.8 \sin 1.5 = -0.756"/>. With <M x="d_h = 40"/> there are 20 pairs. The first completes a turn in{" "}
                <M x="2\pi = 6.3"/> positions and distinguishes neighbouring tokens, and the last needs 39,600 positions and changes little within the
                context of 256. To extend the context of a trained model, Chen et al. (2023) replace the position <M x="m"/> by{" "}
                <M x="m L / L'"/>, where <M x="L"/> is the trained and <M x="L'"/> the new length. All angles then stay in the range seen in training, and a
                short fine-tuning adapts the model to the smaller angle between neighbours.
            </p>} ko={<p>
                예를 들어 <M x="\theta = 0.5"/>인 쌍 하나에서 <M x="q = (1, 0)"/>, <M x="k = (0.6, 0.8)"/>이라 하자. 위치가 2와 1이면 거리는 −1이고
                score는 <M x="0.6\cos 0.5 + 0.8 \sin 0.5 = 0.910"/>이다. 위치가 9와 8이어도 같은 값이고, 2와 5이면{" "}
                <M x="0.6 \cos 1.5 - 0.8 \sin 1.5 = -0.756"/>이다. <M x="d_h = 40"/>이면 쌍은 20개이다. 첫 쌍은 <M x="2\pi = 6.3"/> 위치마다 한 바퀴를 돌아 이웃한
                token을 구별하고, 마지막 쌍은 한 바퀴에 39,600 위치가 필요하여 256 token의 context 안에서는 거의 변하지 않는다. 학습한 모델의 context를 늘리기 위해 Chen et
                al.(2023)은 위치 <M x="m"/>을 <M x="m L / L'"/>으로 바꾼다. <M x="L"/>은 학습한 길이, <M x="L'"/>은 새 길이이다. 그러면 모든 각도가 학습에서 본 범위에 머물고, 짧은
                fine-tuning으로 이웃 token 사이의 작아진 각도에 적응시킨다.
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
                <li><strong>Grouped-query attention</strong> (Ainslie et al., 2023). The <M x="H"/> query heads are divided into <M x="g"/> groups, and
                    each group shares one key head and one value head. The case <M x="g = H"/> is multi-head attention, and <M x="g = 1"/> is multi-query
                    attention (Shazeer, 2019). The projections <M x="W_k"/> and <M x="W_v"/> shrink from <M x="d \times d"/> to{" "}
                    <M x="d \times g d_h"/>. The purpose is not the saving of parameters but the smaller key-value cache during decoding, derived
                    below. The model on this page has four query heads and two key-value heads.</li>
                <li><strong>Tied embeddings</strong> (Press &amp; Wolf, 2016). The token embedding matrix also computes the output
                    scores, <M x="z = E\, \operatorname{RMSNorm}(x)"/>. The score of a token is then the inner product of its embedding with the final
                    state, so tokens with similar embeddings receive similar scores. This saves <M x="2048 \cdot 160 = 327{,}680"/> parameters. An
                    untied model would be 22% larger.</li>
            </ul>} ko={<ul>
                <li><strong>RMSNorm</strong>(Zhang &amp; Sennrich, 2019)은 layer normalization에서 평균을 빼는 과정과 bias를 생략한다. 계산이 더
                    적고 성능은 비슷하다.</li>
                <li><strong>SwiGLU</strong>(Shazeer, 2020). SiLU를 거친 projection 하나가 다른 projection을 성분별로 조절한다. 행렬이 두 개에서
                    세 개로 늘어나므로, 파라미터 수를 비슷하게 유지하기 위해 hidden dimension을 약 <M x="\tfrac{8}{3} d"/>로 줄인다.</li>
                <li><strong>Grouped-query attention</strong>(Ainslie et al., 2023). Query head <M x="H"/>개를 <M x="g"/>개의 group으로 나누고, 각
                    group이 key head 하나와 value head 하나를 함께 쓴다. <M x="g = H"/>이면 multi-head attention, <M x="g = 1"/>이면 multi-query
                    attention(Shazeer, 2019)이다. <M x="W_k"/>와 <M x="W_v"/>는 <M x="d \times d"/>에서 <M x="d \times g d_h"/>로 작아진다. 주된 목적은 파라미터의
                    절약이 아니라 decoding에서 쓰는 key-value cache를 줄이는 것이며, 그 크기는 아래에서 유도한다. 이 페이지의 모델은 query head가 네 개, key-value head가 두
                    개이다.</li>
                <li><strong>Tied embedding</strong>(Press &amp; Wolf, 2016). Token embedding 행렬로 출력 score도 계산한다.
                    즉 <M x="z = E\, \operatorname{RMSNorm}(x)"/>이다. Token의 score는 그 embedding과 마지막 상태의 내적이므로, embedding이 비슷한 token은 비슷한
                    score를 받는다. 이로써 파라미터 <M x="2048 \cdot 160 = 327{,}680"/>개를 줄인다. 행렬을 따로 두면 모델이 22% 커진다.</li>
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
                The second term is the loss due to the finite model and the third the loss due to the finite data. The training cost follows from
                counting operations. A forward pass uses each weight in about one multiplication and one addition per token, that
                is <M x="2N"/> operations, and the backward pass costs about twice as much, so <M x="C \approx 6ND"/> (Kaplan et al., 2020). For a fixed
                budget <M x="C"/>, a larger model must be trained on fewer tokens, which leads to a constrained minimisation.
            </p>} ko={<p>
                둘째 항은 모델이 유한해서 생기는 loss이고, 셋째 항은 데이터가 유한해서 생기는 loss이다. 학습 계산량은 연산의 수를 세어 얻는다. Forward 계산에서는 token마다 weight 하나에
                곱셈과 덧셈이 약 한 번씩 필요하므로 <M x="2N"/>번의 연산이 들고, backward 계산에는 그 두 배가 든다. 따라서 <M x="C \approx 6ND"/>이다(Kaplan et
                al., 2020). 계산량 <M x="C"/>가 정해져 있으면 큰 모델일수록 적은 token으로 학습해야 하므로, 제약이 있는 최소화 문제가 된다.
            </p>}/>
            <Theorem title={t("compute-optimal allocation", "compute-optimal allocation")}>
                <T en={<p>Subject to <M x="6ND = C"/>, the loss <M x="L(N, D)"/> has a unique minimum at</p>}
                   ko={<p>제약 <M x="6ND = C"/>에서 loss <M x="L(N, D)"/>는 다음 점에서 유일한 최솟값을 갖는다.</p>}/>
                <Equation x="N^\star = G \left( \frac{C}{6} \right)^{\frac{\beta}{\alpha + \beta}}, \qquad D^\star = \frac{1}{G} \left( \frac{C}{6} \right)^{\frac{\alpha}{\alpha + \beta}}, \qquad G = \left( \frac{\alpha A}{\beta B} \right)^{\frac{1}{\alpha + \beta}}" terms={[
                    ["N^\\star, D^\\star", t("optimal number of parameters and training tokens", "최적 파라미터 수와 학습 token 수")],
                    ["C", t("training compute in floating-point operations", "학습 계산량. floating-point 연산의 수")],
                    ["A, B, \\alpha, \\beta", t("fitted constants of the loss", "loss 식의 추정 상수")],
                    ["G", t("constant that does not depend on C", "C에 의존하지 않는 상수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Substitute <M x="D = C/(6N)"/> and write <M x="\nu = \log N"/>. Up to the constant <M x="E"/>, the loss
                    is <M x="f(\nu) = A e^{-\alpha \nu} + B (C/6)^{-\beta} e^{\beta \nu}"/>, a sum of two strictly convex functions that tends to infinity
                    for <M x="\nu \to \pm\infty"/>. It therefore has exactly one stationary point, the minimum. Setting{" "}
                    <M x="f'(\nu) = 0"/> gives <M x="\alpha A N^{-\alpha} = \beta B (C/6)^{-\beta} N^{\beta} = \beta B D^{-\beta}"/>. The first equality
                    yields <M x="N^{\alpha + \beta} = \frac{\alpha A}{\beta B} (C/6)^{\beta}"/>, which is the formula for <M x="N^\star"/>, and{" "}
                    <M x="D^\star = C / (6 N^\star)"/> has the exponent <M x="1 - \frac{\beta}{\alpha+\beta} = \frac{\alpha}{\alpha+\beta}"/>.
                </p>} ko={<p>
                    <M x="D = C/(6N)"/>을 대입하고 <M x="\nu = \log N"/>으로 두자. 상수 <M x="E"/>를 빼면 loss는{" "}
                    <M x="f(\nu) = A e^{-\alpha \nu} + B (C/6)^{-\beta} e^{\beta \nu}"/>이다. 이는 strictly convex인 두 함수의 합이고{" "}
                    <M x="\nu \to \pm\infty"/>에서 무한대로 커지므로, 정류점은 최소점 하나뿐이다. <M x="f'(\nu) = 0"/>으로 두면{" "}
                    <M x="\alpha A N^{-\alpha} = \beta B (C/6)^{-\beta} N^{\beta} = \beta B D^{-\beta}"/>이다. 첫 등식에서{" "}
                    <M x="N^{\alpha + \beta} = \frac{\alpha A}{\beta B} (C/6)^{\beta}"/>를 얻고, 이것이 <M x="N^\star"/>의 식이다.{" "}
                    <M x="D^\star = C / (6 N^\star)"/>의 지수는 <M x="1 - \frac{\beta}{\alpha+\beta} = \frac{\alpha}{\alpha+\beta}"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The condition <M x="\alpha A / N^{\alpha} = \beta B / D^{\beta}"/> states that a small relative increase of the model and of the data lowers the
                loss by the same amount. With the constants above, the exponents are <M x="0.28/0.62 = 0.45"/> for <M x="N^\star"/> and 0.55
                for <M x="D^\star"/>, so model size and data should grow at similar rates. Kaplan et al. had obtained 0.73 and 0.27, which favours
                much larger models.
            </p>} ko={<p>
                조건 <M x="\alpha A / N^{\alpha} = \beta B / D^{\beta}"/>는 모델과 데이터를 같은 작은 비율로 늘렸을 때 loss가 같은 양만큼 줄어든다는 뜻이다. 위의 상수를 쓰면{" "}
                <M x="N^\star"/>의 지수는 <M x="0.28/0.62 = 0.45"/>, <M x="D^\star"/>의 지수는 0.55이므로, 모델 크기와 데이터를 비슷한 비율로 늘려야 한다. Kaplan et al.이
                얻은 값은 0.73과 0.27로, 모델을 훨씬 크게 하는 쪽이었다.
            </p>}/>
            <Example title={t("the budget of Chinchilla", "Chinchilla의 계산량")}>
                <T en={<p>
                    Chinchilla has 70 billion parameters and was trained on 1.4 trillion tokens, a ratio of 20 tokens per parameter and{" "}
                    <M x="C = 6 \cdot 7{\times}10^{10} \cdot 1.4{\times}10^{12} = 5.88 \times 10^{23}"/> operations. For this budget the formula with the rounded
                    constants gives <M x="N^\star = 3.2 \times 10^{10}"/> and <M x="D^\star = 3.0 \times 10^{12}"/>, not the values of Chinchilla. The predicted
                    losses are 1.930 at the optimum and 1.937 for Chinchilla, so the minimum is flat. Besiroglu et al. (2024) reconstructed the data and
                    found that the published constants fit it poorly. Their
                    estimate <M x="A = 482"/>, <M x="B = 2085"/>, <M x="\alpha = 0.348"/>, <M x="\beta = 0.366"/> gives{" "}
                    <M x="N^\star = 7.3 \times 10^{10}"/> and <M x="D^\star = 1.3 \times 10^{12}"/>, about 18 tokens per parameter.
                </p>} ko={<p>
                    Chinchilla는 파라미터 700억 개로 1.4조 token을 학습했다. 파라미터당 token은 20개이고 계산량은{" "}
                    <M x="C = 6 \cdot 7{\times}10^{10} \cdot 1.4{\times}10^{12} = 5.88 \times 10^{23}"/>이다. 반올림한 상수로 이 계산량의 최적점을 구하면{" "}
                    <M x="N^\star = 3.2 \times 10^{10}"/>, <M x="D^\star = 3.0 \times 10^{12}"/>으로 Chinchilla와 다르다. 예측한 loss는 최적점에서 1.930, Chinchilla에서
                    1.937이므로 최소점 근처는 평평하다. Besiroglu et al.(2024)은 데이터를 복원하여 발표된 상수가 데이터에 잘 맞지 않음을 확인했다. 이들이 추정한{" "}
                    <M x="A = 482"/>, <M x="B = 2085"/>, <M x="\alpha = 0.348"/>, <M x="\beta = 0.366"/>을 쓰면{" "}
                    <M x="N^\star = 7.3 \times 10^{10}"/>, <M x="D^\star = 1.3 \times 10^{12}"/>이고 파라미터당 약 18 token이다.
                </p>}/>
            </Example>
            <T en={<p>
                The constants depend on the corpus and tokenizer and do not apply to the model on this page, which was trained on 81.9 million tokens
                with 1.47 million parameters, a ratio of 56. Compute-optimal also refers to training cost only. If a model is used often, a smaller
                model trained on more data than <M x="D^\star"/> has a higher training cost for the same loss but a lower cost per generated token.
            </p>} ko={<p>
                이 상수는 corpus와 tokenizer에 따라 달라지므로 이 페이지의 모델에는 적용되지 않는다. 이 페이지의 모델은 파라미터 147만 개로 8,190만 token을 학습했으며, 비율은 56이다. 또한
                compute-optimal은 학습 계산량만을 기준으로 한다. 모델을 자주 사용한다면, 작은 모델을 <M x="D^\star"/>보다 많은 데이터로 학습하는 편이 같은 loss에서 학습 비용은 크지만 생성하는
                token당 비용은 작다.
            </p>}/>

            <h2>Decoding</h2>
            <T en={<p>
                Generation repeatedly samples a token from the predicted distribution and appends it to the input. Always choosing the most probable
                token, or searching for the most probable sequence, tends to produce repetitive text (Holtzman et al., 2019), whereas sampling from
                the full distribution occasionally selects one of the many tokens with very small probability. Three modifications control this.
            </p>} ko={<p>
                생성은 예측한 분포에서 token 하나를 sampling하여 입력 뒤에 붙이는 과정을 반복한다. 항상 확률이 가장 높은 token을 고르거나 확률이 가장 높은 sequence를 찾으면 같은 말을
                되풀이하는 글이 나오기 쉽다(Holtzman et al., 2019). 반대로 전체 분포에서 sampling하면 확률이 아주 작은 수많은 token 중 하나가 가끔 뽑힌다. 이를 조절하는 방법은 세
                가지이다.
            </p>}/>
            <T en={<ul>
                <li><strong>Temperature.</strong> The scores are divided by <M x="\tau"/> before the softmax. The ratio of two probabilities
                    becomes <M x="e^{(z_a - z_b)/\tau}"/>, so <M x="\tau < 1"/> sharpens the distribution, <M x="\tau \to 0"/> selects the maximum
                    and <M x="\tau \to \infty"/> gives the uniform distribution.</li>
                <li><strong>Top-k sampling.</strong> Only the <M x="k"/> most probable tokens are kept and renormalised. The number of candidates does not
                    depend on the shape of the distribution.</li>
                <li><strong>Top-p (nucleus) sampling.</strong> The smallest set of tokens whose probabilities sum to at least <M x="p"/> is kept and
                    renormalised (Holtzman et al., 2019). The number of candidates adapts to the distribution:</li>
            </ul>} ko={<ul>
                <li><strong>Temperature.</strong> Softmax 이전의 score를 <M x="\tau"/>로 나눈다. 두 확률의 비는{" "}
                    <M x="e^{(z_a - z_b)/\tau}"/>가 된다. 따라서 <M x="\tau < 1"/>이면 분포가 뾰족해지고, <M x="\tau \to 0"/>이면 최댓값만
                    선택하며, <M x="\tau \to \infty"/>이면 균등 분포가 된다.</li>
                <li><strong>Top-k sampling.</strong> 확률이 높은 token <M x="k"/>개만 남기고 renormalize한다. 후보의 수는 분포의 모양과 무관하다.</li>
                <li><strong>Top-p(nucleus) sampling.</strong> 확률의 합이 <M x="p"/> 이상이 되는 가장 작은 token 집합만 남기고 renormalize한다(Holtzman et al.,
                    2019). 후보의 수가 분포에 따라 달라진다.</li>
            </ul>}/>
            <Equation x="V_p = \min \Big\{ V' \subseteq \mathcal{V} : \sum_{w \in V'} P(w \mid w_{<t}) \ge p \Big\}, \qquad P_p(w) \propto P(w \mid w_{<t})\, [\, w \in V_p \,]" terms={[
                ["P(w \\mid w_{<t})", t("predicted probability of token w after temperature", "temperature를 적용한 token w의 예측 확률")],
                ["V_p", t("nucleus: the most probable tokens that together reach p", "nucleus. 합이 p에 이르는 확률이 큰 token들")],
                ["p", t("threshold between 0 and 1", "0과 1 사이의 기준값")],
                ["P_p(w)", t("distribution from which the next token is sampled", "다음 token을 sampling하는 분포")],
                ["[\\cdot]", t("1 if the condition holds, otherwise 0", "조건이 성립하면 1, 아니면 0")],
            ]}/>
            <Example title={t("five tokens", "token 다섯 개")}>
                <T en={<p>Let the scores be <M x="z = (3, 2, 1, 0, -1)"/>. The softmax gives:</p>}
                   ko={<p>Score가 <M x="z = (3, 2, 1, 0, -1)"/>이면 softmax의 값은 다음과 같다.</p>}/>
                <table>
                    <thead><tr><th><M x="\tau"/></th><th><M x="P_1"/></th><th><M x="P_2"/></th><th><M x="P_3"/></th><th><M x="P_4"/></th><th><M x="P_5"/></th><th>{t("entropy (nats)", "entropy(nat)")}</th></tr></thead>
                    <tbody>
                        <tr><th>0.5</th><td>0.865</td><td>0.117</td><td>0.016</td><td>0.002</td><td>0.000</td><td>0.458</td></tr>
                        <tr><th>1</th><td>0.636</td><td>0.234</td><td>0.086</td><td>0.032</td><td>0.012</td><td>1.000</td></tr>
                        <tr><th>2</th><td>0.429</td><td>0.260</td><td>0.158</td><td>0.096</td><td>0.058</td><td>1.394</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    At <M x="\tau = 1"/>, top-k with <M x="k = 2"/> gives <M x="(0.636, 0.234)/0.870 = (0.731, 0.269)"/>. For top-p with{" "}
                    <M x="p = 0.9"/> the cumulative sums are 0.636, 0.870 and 0.957. The first sum that reaches 0.9 is the third, so three tokens remain with
                    probabilities 0.665, 0.245 and 0.090. If the temperature is first set to 0.5, two tokens already reach 0.982, and the same
                    threshold leaves only two. The order of the operations therefore matters. The demo applies the temperature first.
                </p>} ko={<p>
                    <M x="\tau = 1"/>에서 <M x="k = 2"/>인 top-k를 적용하면 <M x="(0.636, 0.234)/0.870 = (0.731, 0.269)"/>이다.{" "}
                    <M x="p = 0.9"/>인 top-p에서는 누적합이 0.636, 0.870, 0.957이다. 0.9에 처음 도달하는 것은 셋째 합이므로 token 세 개가 남고 확률은 0.665, 0.245, 0.090이
                    된다. 먼저 temperature를 0.5로 두면 token 두 개의 합이 이미 0.982이므로 같은 기준값에서 두 개만 남는다. 따라서 연산의 순서가 결과에 영향을 준다. Demo는
                    temperature를 먼저 적용한다.
                </p>}/>
            </Example>

            <h2>{t("Key-Value Cache", "Key-value cache")}</h2>
            <T en={<p>
                Because of the causal mask, the output at a position does not depend on later tokens. The keys and values of earlier tokens
                therefore do not change during generation. They are stored in a key-value cache, and each new token requires the
                computation of one position only. The new query is compared with all stored keys. Per block, the token at position <M x="t"/> costs{" "}
                <M x="O(d^2)"/> for the projections and the feed-forward network and <M x="O(t\, d)"/> for attention. Without a cache all{" "}
                <M x="t"/> positions are recomputed. For 256 tokens this amounts to <M x="256 \cdot 257 / 2 = 32{,}896"/> positions instead of 256. The
                memory of the cache is
            </p>} ko={<p>
                Causal mask가 있으므로 한 위치의 출력은 이후의 token에 의존하지 않는다. 따라서 생성하는 동안 앞선 token의 key와 value는 바뀌지 않는다. 이를 key-value cache에
                저장하면 새 token마다 한 위치만 계산하면 된다. 새 query는 저장된 모든 key와 비교한다. Block마다 위치 <M x="t"/>의 token에는 projection과 feed-forward
                network에 <M x="O(d^2)"/>, attention에 <M x="O(t\, d)"/>의 연산이 든다. Cache가 없으면 <M x="t"/>개 위치를 모두 다시 계산한다. Token 256개를 생성하면
                계산하는 위치는 256개가 아니라 <M x="256 \cdot 257 / 2 = 32{,}896"/>개가 된다. Cache의 메모리는 다음과 같다.
            </p>}/>
            <Equation x="\text{memory} = 2\, L\, n\, g\, d_h\, b" terms={[
                ["2", t("keys and values", "key와 value 두 가지")],
                ["L", t("number of blocks", "block의 수")],
                ["n", t("number of tokens in the context", "context의 token 수")],
                ["g", t("number of key-value heads", "key-value head의 수")],
                ["d_h", t("dimension of a head", "head의 차원")],
                ["b", t("bytes per number", "수 하나의 byte 수")],
            ]}/>
            <T en={<p>
                For the model on this page, <M x="2 \cdot 4 \cdot 256 \cdot 2 \cdot 40 = 163{,}840"/> numbers are stored, half as many as with four
                key-value heads. For a model with 32 blocks, <M x="d_h = 128"/>, 8,192 tokens and two bytes per number, 32 key-value heads require 4 GiB per
                sequence and 8 heads 1 GiB. Every new token must read this memory once, so its size affects the speed as well as the capacity. Ainslie et al.
                (2023) report that grouped-query attention reaches a quality close to multi-head attention at a speed close to multi-query attention. The demo
                uses this cache.
            </p>} ko={<p>
                이 페이지의 모델은 <M x="2 \cdot 4 \cdot 256 \cdot 2 \cdot 40 = 163{,}840"/>개의 수를 저장하며, key-value head가 네 개일 때의 절반이다. Block 32개, <M x="d_h = 128"/>,
                token 8,192개, 수 하나에 2 byte인 모델에서는 sequence 하나에 key-value head가 32개이면 4 GiB, 8개이면 1 GiB가 필요하다. 새 token마다 이 메모리를 한 번 읽어야 하므로
                cache의 크기는 용량뿐 아니라 속도에도 영향을 준다. Ainslie et al.(2023)은 grouped-query attention이 multi-head attention에 가까운 품질과 multi-query attention에 가까운
                속도를 보인다고 보고한다. Demo도 이 cache를 사용한다.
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

            <T en={<p>
                The small effect follows from the size of the rounding error. A row <M x="w"/> of a matrix is stored as integers with a common step:
            </p>} ko={<p>
                영향이 작은 이유는 반올림 오차의 크기로 설명된다. 행렬의 한 행 <M x="w"/>를 공통의 간격을 갖는 정수로 저장한다.
            </p>}/>
            <Equation x="\Delta = \frac{\max_j |w_j|}{127}, \qquad q_j = \operatorname{round}\!\left( \frac{w_j}{\Delta} \right), \qquad |w_j - \Delta q_j| \le \frac{\Delta}{2}, \qquad \operatorname{rms} \approx \frac{\Delta}{\sqrt{12}}" terms={[
                ["w_j", t("j-th weight of the row", "행의 j번째 weight")],
                ["\\Delta", t("new term: quantization step of the row", "새로 추가된 항. 이 행의 quantization 간격")],
                ["q_j", t("stored integer between −127 and 127", "저장하는 정수. −127과 127 사이")],
                ["\\operatorname{rms}", t("root-mean-square error if the error is uniform on an interval of length Δ", "오차가 길이 Δ인 구간에서 균등 분포일 때의 root-mean-square error")],
            ]}/>
            <T en={<p>
                The variance of a uniform distribution of width <M x="\Delta"/> is <M x="\Delta^2/12"/>, which gives the last expression. For the row{" "}
                <M x="(0.50, -1.27, 0.013)"/> the step is 0.01, the integers are <M x="(50, -127, 1)"/>, and the restored row is{" "}
                <M x="(0.50, -1.27, 0.01)"/>. If the second weight were −12.7, the step would be 0.1 and the third weight would be rounded to zero. One large
                value thus reduces the precision of its whole row, which is why each row has its own scale here. In large models the activations contain
                such outliers, and LLM.int8() computes the affected dimensions in 16 bits (Dettmers et al., 2022).
            </p>} ko={<p>
                폭이 <M x="\Delta"/>인 균등 분포의 분산은 <M x="\Delta^2/12"/>이므로 마지막 식을 얻는다. 행이 <M x="(0.50, -1.27, 0.013)"/>이면 간격은 0.01, 정수는{" "}
                <M x="(50, -127, 1)"/>이고 복원한 행은 <M x="(0.50, -1.27, 0.01)"/>이다. 둘째 weight가 −12.7이라면 간격은 0.1이 되고 셋째 weight는 0으로 반올림된다. 이처럼 큰 값
                하나가 행 전체의 정밀도를 낮추므로, 여기서는 행마다 scale을 따로 둔다. 큰 모델에서는 activation에 이런 outlier가 나타나며, LLM.int8()은 해당 차원만 16 bit로
                계산한다(Dettmers et al., 2022).
            </p>}/>

            <h2>Post-Training</h2>
            <T en={<p>
                A pretrained model continues text and does not answer requests. Instruction-following models are obtained in further stages.
            </p>} ko={<p>
                Pretraining만 한 모델은 글을 이어 쓸 뿐 요청에 답하지는 않는다. Instruction을 따르는 모델은 추가 단계를 거쳐 얻는다.
            </p>}/>
            <h3>{t("Supervised fine-tuning and human feedback", "Supervised fine-tuning과 human feedback")}</h3>
            <T en={<p>
                In supervised fine-tuning, training continues with the same objective on pairs of an instruction and an answer written by people. Only
                the tokens of the answer enter the loss. This teaches the format of an answer, but the loss treats every deviation from the reference
                answer alike. Reinforcement learning from human feedback (RLHF) uses comparisons instead (Ouyang et al., 2022). People choose the better
                of two answers <M x="y_w"/> and <M x="y_l"/> to a prompt <M x="x"/>, a reward model <M x="r"/> is fitted to these choices, and the language model
                is optimised against the reward while staying close to the supervised model:
            </p>} ko={<p>
                Supervised fine-tuning에서는 사람이 작성한 instruction과 답의 쌍으로 같은 목적 함수의 학습을 계속한다. Loss에는 답의 token만 들어간다. 이 단계에서 모델은 답의 형식을 배우지만,
                loss는 기준 답과 다른 모든 답을 똑같이 취급한다. RLHF(reinforcement learning from human feedback)는 그 대신 비교를 쓴다(Ouyang et al., 2022). 사람이
                prompt <M x="x"/>에 대한 두 답 <M x="y_w"/>, <M x="y_l"/> 중 나은 쪽을 고르고, 이 선택에 맞추어 reward model <M x="r"/>를 학습한 뒤, supervised 모델에서 크게 벗어나지
                않게 하면서 reward를 최대화하도록 language model을 학습한다.
            </p>}/>
            <Equation x="\begin{gathered} P(y_w \succ y_l \mid x) = \sigma\big( r(x, y_w) - r(x, y_l) \big), \\[6pt] \max_{\pi}\; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[ r(x, y) \big] - \beta \operatorname{KL}\big( \pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x) \big) \end{gathered}" terms={[
                ["y_w, y_l", t("preferred and rejected answer", "선호된 답과 선택되지 않은 답")],
                ["r(x, y)", t("new term: reward of answer y to prompt x", "새로 추가된 항. prompt x에 대한 답 y의 reward")],
                ["\\sigma", t("logistic function 1/(1 + e^{−u})", "logistic 함수 1/(1 + e^{−u})")],
                ["\\pi, \\pi_{\\text{ref}}", t("language model being trained and the supervised model", "학습하는 language model과 supervised 모델")],
                ["\\beta", t("weight of the divergence from the supervised model", "supervised 모델과의 divergence에 대한 weight")],
            ]}/>
            <T en={<p>
                Without the second term the optimum would place all probability on the answer with the highest reward, including answers that
                exploit errors of the reward model. RLHF solves this problem with PPO. Direct preference optimization (DPO) eliminates the reward model
                (Rafailov et al., 2023).
            </p>} ko={<p>
                둘째 항이 없으면 최적해는 reward가 가장 높은 답에 모든 확률을 두며, 여기에는 reward model의 오류를 이용하는 답도 포함된다. RLHF는 이 문제를 PPO로 푼다. DPO(direct
                preference optimization)는 reward model을 없앤다(Rafailov et al., 2023).
            </p>}/>
            <Theorem title="DPO">
                <T en={<p>
                    If the preferences follow the model above and <M x="\pi"/> is the maximiser of the regularised objective for the reward <M x="r"/>, then
                    fitting <M x="r"/> to the preferences by maximum likelihood is equivalent to minimising
                </p>} ko={<p>
                    선호가 위의 모델을 따르고 <M x="\pi"/>가 reward <M x="r"/>에 대한 regularized 목적 함수의 최적해이면, <M x="r"/>를 maximum likelihood로 선호 데이터에 맞추는 것은
                    다음을 최소화하는 것과 같다.
                </p>}/>
                <Equation x="\mathcal{L}_{\text{DPO}}(\pi) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]" terms={[
                    ["(x, y_w, y_l)", t("prompt with preferred and rejected answer from the data", "데이터의 prompt, 선호된 답, 선택되지 않은 답")],
                    ["\\pi, \\pi_{\\text{ref}}", t("language model being trained and the fixed supervised model", "학습하는 language model과 고정된 supervised 모델")],
                    ["\\beta", t("weight of the divergence", "divergence의 weight")],
                    ["\\sigma", t("logistic function", "logistic 함수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Fix <M x="x"/> and define <M x="\pi^\star(y) = \pi_{\text{ref}}(y)\, e^{r(y)/\beta} / Z"/> with <M x="Z = \sum_y \pi_{\text{ref}}(y)\, e^{r(y)/\beta}"/>.
                    Taking logarithms gives <M x="r(y) = \beta \log(\pi^\star(y)/\pi_{\text{ref}}(y)) + \beta \log Z"/>. Inserted into the objective,
                </p>} ko={<p>
                    <M x="x"/>를 고정하고 <M x="\pi^\star(y) = \pi_{\text{ref}}(y)\, e^{r(y)/\beta} / Z"/>,{" "}
                    <M x="Z = \sum_y \pi_{\text{ref}}(y)\, e^{r(y)/\beta}"/>로 정의하자. 로그를 취하면{" "}
                    <M x="r(y) = \beta \log(\pi^\star(y)/\pi_{\text{ref}}(y)) + \beta \log Z"/>이다. 이를 목적 함수에 대입하면 다음과 같다.
                </p>}/>
                <Equation x="\sum_y \pi(y) \left[ \beta \log \frac{\pi^\star(y)}{\pi_{\text{ref}}(y)} + \beta \log Z - \beta \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} \right] = \beta \log Z - \beta \operatorname{KL}(\pi \,\|\, \pi^\star)" terms={[
                    ["\\pi^\\star", t("candidate for the maximiser", "최적해의 후보")],
                    ["Z", t("normalising constant, which depends on x but not on y", "normalization 상수. x에는 의존하지만 y에는 의존하지 않는다")],
                    ["\\beta", t("weight of the divergence", "divergence의 weight")],
                ]}/>
                <T en={<p>
                    The divergence is non-negative and vanishes only at <M x="\pi = \pi^\star"/>, so <M x="\pi^\star"/> is the unique maximiser. Conversely, every
                    Policy <M x="\pi"/> is the maximiser for the reward <M x="\beta \log(\pi/\pi_{\text{ref}}) + \beta \log Z(x)"/>. In the difference{" "}
                    <M x="r(x, y_w) - r(x, y_l)"/> the term <M x="\beta \log Z(x)"/> cancels, because it is the same for both answers. Inserting the
                    difference into the preference model and taking the negative log-likelihood gives the stated loss.
                </p>} ko={<p>
                    Divergence는 음이 아니고 <M x="\pi = \pi^\star"/>일 때만 0이므로 <M x="\pi^\star"/>가 유일한 최적해이다. 거꾸로 모든
                    Policy <M x="\pi"/>는 reward가 <M x="\beta \log(\pi/\pi_{\text{ref}}) + \beta \log Z(x)"/>일 때의 최적해이다. 차이{" "}
                    <M x="r(x, y_w) - r(x, y_l)"/>에서 <M x="\beta \log Z(x)"/>는 두 답에 공통이므로 소거된다. 이 차이를 선호 모델에 대입하고 negative log-likelihood를 취하면 위의
                    loss를 얻는다.
                </p>}/>
            </Proof>
            <T en={<p>
                DPO requires only log-likelihoods of the two answers under both models and no sampling. Its training data, however, are fixed, whereas
                RLHF evaluates answers generated by the current model. For problems whose answers can be checked automatically, such as mathematics and
                code, the check itself can serve as the reward, and long reasoning can emerge from reinforcement learning (DeepSeek-AI, 2025). The
                algorithms are treated in detail on the <a href={`${RL}/rlhf`}>RLHF</a>, <a href={`${RL}/dpo`}>DPO</a> and{" "}
                <a href={`${RL}/grpo`}>GRPO</a> pages of the reinforcement learning notes.
            </p>} ko={<p>
                DPO는 두 모델에서 두 답의 log-likelihood만 계산하면 되고 sampling이 필요 없다. 다만 학습 데이터가 고정되어 있다. RLHF는 현재 모델이 생성한 답을 평가한다. 수학이나 코드처럼
                답을 자동으로 확인할 수 있는 문제에서는 확인 결과를 그대로 reward로 쓸 수 있으며, 강화학습 과정에서 긴 reasoning이 나타날 수 있다(DeepSeek-AI, 2025). 알고리즘의 자세한 내용은
                강화학습 노트의 <a href={`${RL}/rlhf?lang=ko`}>RLHF</a>, <a href={`${RL}/dpo?lang=ko`}>DPO</a>,{" "}
                <a href={`${RL}/grpo?lang=ko`}>GRPO</a> 페이지에 있다.
            </p>}/>

            <h3>LoRA</h3>
            <T en={<p>
                Updating all weights of a large model for every task requires gradients, optimiser states and a full copy of the weights per task. LoRA
                freezes the weights and learns a low-rank update (Hu et al., 2021):
            </p>} ko={<p>
                큰 모델의 모든 weight를 task마다 갱신하려면 전체 gradient와 optimizer state가 필요하고, task마다 weight 전체를 따로 저장해야 한다. LoRA는 기존 weight를 고정하고
                low-rank update만 학습한다(Hu et al., 2021).
            </p>}/>
            <Equation x="W' = W + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r}, \quad A \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad B_{\text{init}} = 0" terms={[
                ["W", t("frozen pretrained matrix", "고정된 pretrained 행렬")],
                ["A, B", t("new term: trained matrices; A starts from random values", "새로 추가된 항. 학습하는 행렬. A는 무작위 값에서 시작한다")],
                ["r", t("rank of the update", "update의 rank")],
                ["\\alpha", t("constant that scales the update", "update의 크기를 정하는 상수")],
                ["d_{\\text{in}}, d_{\\text{out}}", t("dimensions of the matrix", "행렬의 차원")],
            ]}/>
            <T en={<p>
                Since <M x="B"/> starts at zero, training starts exactly at the pretrained model. The number of trained parameters per matrix
                is <M x="r(d_{\text{in}} + d_{\text{out}})"/> instead of <M x="d_{\text{in}} d_{\text{out}}"/>. For a <M x="160 \times 160"/> matrix of the
                model on this page and <M x="r = 4"/> it would be 1,280 instead of 25,600. After training, <M x="W'"/> can be computed once and replaces{" "}
                <M x="W"/>, so inference costs nothing extra. The method assumes that the change needed for the task has low rank.
            </p>} ko={<p>
                <M x="B"/>가 0에서 시작하므로 학습은 정확히 pretrained 모델에서 출발한다. 행렬 하나에서 학습하는 파라미터 수는 <M x="d_{\text{in}} d_{\text{out}}"/>이 아니라{" "}
                <M x="r(d_{\text{in}} + d_{\text{out}})"/>이다. 이 페이지 모델의 <M x="160 \times 160"/> 행렬에 <M x="r = 4"/>를 쓴다면 25,600개 대신 1,280개이다. 학습이 끝나면{" "}
                <M x="W'"/>을 한 번 계산하여 <M x="W"/>를 대체할 수 있으므로 inference 비용은 늘지 않는다. 이 방법은 task에 필요한 변화의 rank가 낮다고 가정한다.
            </p>}/>

            <h2>Mixture of Experts</h2>
            <T en={<p>
                In a dense model every token uses all parameters. A mixture-of-experts layer replaces the feed-forward network by <M x="K"/> networks of
                the same form, called experts, and a router that selects a few of them for each token (Fedus et al., 2021):
            </p>} ko={<p>
                Dense 모델에서는 모든 token이 모든 파라미터를 쓴다. Mixture-of-experts layer는 feed-forward network를 expert라 부르는 같은 형태의 network <M x="K"/>개로 바꾸고, router가
                token마다 그중 몇 개를 고르게 한다(Fedus et al., 2021).
            </p>}/>
            <Equation x="p(x) = \operatorname{softmax}(W_r x), \qquad y = \sum_{i \in \mathcal{T}(x)} p_i(x)\, \operatorname{FFN}_i(x), \qquad \mathcal{L}_{\text{aux}} = \lambda K \sum_{i=1}^{K} f_i \bar p_i" terms={[
                ["x, y", t("input and output of the layer for one token", "token 하나에 대한 layer의 입력과 출력")],
                ["W_r", t("new term: router matrix", "새로 추가된 항. router 행렬")],
                ["p_i(x)", t("router probability of expert i", "expert i의 router 확률")],
                ["\\mathcal{T}(x)", t("experts with the largest probabilities; one in the Switch Transformer", "확률이 가장 큰 expert들. Switch Transformer에서는 하나")],
                ["K", t("number of experts", "expert의 수")],
                ["f_i, \\bar p_i", t("fraction of the tokens of a batch sent to expert i, and its mean router probability", "batch의 token 중 expert i로 보낸 비율과 router 확률의 평균")],
                ["\\lambda", t("weight of the load-balancing loss, 0.01 in the paper", "load balancing loss의 weight. 논문에서는 0.01")],
            ]}/>
            <T en={<p>
                Without <M x="\mathcal{L}_{\text{aux}}"/> the router can send most tokens to a few experts, which then receive all the training signal. For four
                experts, the sum <M x="K \sum f_i \bar p_i"/> is <M x="4 \cdot 4 \cdot \tfrac{1}{16} = 1"/> with uniform use and 4 if one expert receives
                everything. The choice of <M x="\mathcal{T}(x)"/> is not differentiable, and the router learns through the factor <M x="p_i(x)"/>. The number of
                parameters then grows without a proportional growth of the computation. Mixtral, for example, selects 2 of 8 experts per token and uses
                about 13 of its 47 billion parameters (Jiang et al., 2024). All experts must still be held in memory, and the experts on one device must
                receive a similar number of tokens. The model on this page is dense.
            </p>} ko={<p>
                <M x="\mathcal{L}_{\text{aux}}"/>가 없으면 router가 대부분의 token을 소수의 expert로 보내고, 학습 신호도 그 expert에만 전달될 수 있다. Expert가 네 개일 때{" "}
                <M x="K \sum f_i \bar p_i"/>는 균등하게 쓰이면 <M x="4 \cdot 4 \cdot \tfrac{1}{16} = 1"/>이고, 한 expert가 모두 받으면 4이다.{" "}
                <M x="\mathcal{T}(x)"/>의 선택은 미분할 수 없으며, router는 곱해진 <M x="p_i(x)"/>를 통해 학습된다. 이 구조에서는 계산량이 비례해서 늘지 않고도 파라미터를 늘릴 수 있다. 예를 들어
                Mixtral은 token마다 expert 8개 중 2개를 골라 파라미터 470억 개 중 약 130억 개를 쓴다(Jiang et al., 2024). 그러나 모든 expert를 메모리에 두어야 하고, 각 장치의 expert가
                비슷한 수의 token을 받아야 한다. 이 페이지의 모델은 dense 모델이다.
            </p>}/>

            <h2>{t("Retrieval and Long Contexts", "Retrieval과 긴 context")}</h2>
            <T en={<p>
                The weights store only what occurred in training. Retrieval-augmented generation (RAG) adds documents that are looked up for each request
                (Lewis et al., 2020). A retriever encodes the question <M x="x"/> and every document <M x="z"/> as vectors and returns the <M x="k"/>{" "}
                documents with the largest inner products. The generator then reads them together with the question:
            </p>} ko={<p>
                Weight에는 학습에 나온 내용만 저장된다. RAG(retrieval-augmented generation)는 요청마다 찾은 문서를 입력에 더한다(Lewis et al., 2020). Retriever는
                질문 <M x="x"/>와 모든 문서 <M x="z"/>를 벡터로 encoding하고, 내적이 가장 큰 문서 <M x="k"/>개를 고른다. Generator는 이 문서를 질문과 함께 읽는다.
            </p>}/>
            <Equation x="p_\eta(z \mid x) \propto \exp\big( d(z)^{\top} q(x) \big), \qquad p(y \mid x) \approx \sum_{z \in \text{top-}k} p_\eta(z \mid x) \prod_{i} p_\theta(y_i \mid x, z, y_{<i})" terms={[
                ["d(z), q(x)", t("vectors of the document and of the question", "문서와 질문의 벡터")],
                ["p_\\eta", t("new term: distribution of the retriever over documents", "새로 추가된 항. 문서에 대한 retriever의 분포")],
                ["p_\\theta", t("language model that generates the answer", "답을 생성하는 language model")],
                ["y_i", t("i-th token of the answer", "답의 i번째 token")],
                ["k", t("number of retrieved documents", "검색하는 문서의 수")],
            ]}/>
            <T en={<p>
                The knowledge can be updated by exchanging the documents without training, and the answer can be checked against them. If the retriever
                does not find the relevant document, the generator has no advantage over the plain model. Placing more text in the context is not a full
                substitute. The cost grows as derived above, and Liu et al. (2023) found that models use information at the beginning and the end of a long
                input better than information in the middle.
            </p>} ko={<p>
                문서를 바꾸면 학습 없이 지식을 갱신할 수 있고, 답을 문서와 대조할 수도 있다. Retriever가 관련 문서를 찾지 못하면 generator는 원래 모델보다 나을 것이 없다. 더 많은 글을 context에
                넣는 것이 이를 완전히 대신하지는 못한다. 비용이 위에서 유도한 대로 늘어나고, Liu et al.(2023)에 따르면 모델은 긴 입력의 중간에 있는 정보보다 처음과 끝에 있는 정보를 더 잘
                활용한다.
            </p>}/>

            <h2>{t("Evaluation and Hallucination", "평가와 hallucination")}</h2>
            <T en={<p>
                The held-out loss measures the fit to a text distribution, not the usefulness of answers. Benchmarks with fixed answers, such as the 57
                subjects of MMLU (Hendrycks et al., 2020), measure knowledge, and human or automatic comparisons measure the quality of free text. In
                each case the test questions must not occur in the training corpus.
            </p>} ko={<p>
                학습에 사용하지 않은 글의 loss는 글의 분포에 얼마나 잘 맞는지를 측정할 뿐, 답이 유용한지는 측정하지 않는다. MMLU의 57개 과목(Hendrycks et al., 2020)처럼 정답이 정해진 benchmark는
                지식을 측정하고, 사람이나 자동 평가에 의한 비교는 자유롭게 쓴 글의 품질을 측정한다. 어느 경우이든 시험 문제가 학습 corpus에 포함되지 않아야 한다.
            </p>}/>
            <T en={<p>
                A hallucination is a plausible but false statement. It is consistent with the training objective, which rewards likely text and contains no
                term for truth. Kalai et al. (2025) show that generating only valid statements is at least as hard as classifying statements as valid or
                invalid, so facts that occur once in the corpus and follow no pattern are a source of errors even with correct training data. They also
                attribute the persistence of the problem to evaluation. If a correct answer scores 1 and both a wrong answer and “I don't know” score 0, an
                answer that is correct with probability <M x="c"/> has the expected score <M x="c > 0"/>, and guessing is always optimal. If a wrong answer costs{" "}
                <M x="\lambda"/> points, the expected score is <M x="c - \lambda(1-c)"/>, which is positive only for{" "}
                <M x="c > \lambda/(1+\lambda)"/>. With <M x="\lambda = 3"/> a model should answer only if its confidence exceeds 0.75.
            </p>} ko={<p>
                Hallucination은 그럴듯하지만 거짓인 진술이다. 학습 목적 함수는 있을 법한 글에 보상을 주고 참인지를 나타내는 항이 없으므로, 이는 목적 함수와 모순되지 않는다. Kalai et al.(2025)은
                참인 진술만 생성하는 문제가 진술의 참과 거짓을 분류하는 문제보다 쉽지 않음을 보인다. 따라서 corpus에 한 번만 나오고 규칙성이 없는 사실은 학습 데이터에 오류가 없어도
                오류의 원인이 된다. 이들은 문제가 계속되는 이유를 평가 방식에서도 찾는다. 정답이 1점이고 오답과 “모른다”가 모두 0점이면, 확률 <M x="c"/>로 맞는 답의 기대 점수는{" "}
                <M x="c > 0"/>이므로 항상 추측하는 것이 최적이다. 오답에 <M x="\lambda"/>점을 감점하면 기대 점수는 <M x="c - \lambda(1-c)"/>이고,{" "}
                <M x="c > \lambda/(1+\lambda)"/>일 때만 양수이다. <M x="\lambda = 3"/>이면 confidence가 0.75를 넘을 때만 답해야 한다.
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
                <li>N. Shazeer, <a href="https://arxiv.org/abs/1911.02150">Fast Transformer Decoding: One Write-Head is All You Need</a>, 2019.</li>
                <li>O. Press, L. Wolf, <a href="https://arxiv.org/abs/1608.05859">Using the Output Embedding to Improve Language Models</a>, 2016.</li>
                <li>S. Chen, S. Wong, L. Chen, Y. Tian, <a href="https://arxiv.org/abs/2306.15595">Extending Context Window of Large Language Models via Positional Interpolation</a>, 2023.</li>
                <li>J. Kaplan et al., <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a>, 2020.</li>
                <li>J. Hoffmann et al., <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a>, 2022.</li>
                <li>T. Besiroglu, E. Erdil, M. Barnett, J. You, <a href="https://arxiv.org/abs/2404.10102">Chinchilla Scaling: A Replication Attempt</a>, 2024.</li>
                <li>A. Holtzman et al., <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, 2019.</li>
                <li>L. Ouyang et al., <a href="https://arxiv.org/abs/2203.02155">Training Language Models to Follow Instructions with Human Feedback</a>, 2022.</li>
                <li>R. Rafailov et al., <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization: Your Language Model is Secretly a Reward Model</a>, 2023.</li>
                <li>DeepSeek-AI, <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a>, 2025.</li>
                <li>E. J. Hu et al., <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models</a>, 2021.</li>
                <li>W. Fedus, B. Zoph, N. Shazeer, <a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</a>, 2021.</li>
                <li>A. Q. Jiang et al., <a href="https://arxiv.org/abs/2401.04088">Mixtral of Experts</a>, 2024.</li>
                <li>T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer, <a href="https://arxiv.org/abs/2208.07339">LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</a>, 2022.</li>
                <li>P. Lewis et al., <a href="https://arxiv.org/abs/2005.11401">Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</a>, 2020.</li>
                <li>N. F. Liu et al., <a href="https://arxiv.org/abs/2307.03172">Lost in the Middle: How Language Models Use Long Contexts</a>, 2023.</li>
                <li>D. Hendrycks et al., <a href="https://arxiv.org/abs/2009.03300">Measuring Massive Multitask Language Understanding</a>, 2020.</li>
                <li>A. T. Kalai, O. Nachum, S. S. Vempala, E. Zhang, <a href="https://arxiv.org/abs/2509.04664">Why Language Models Hallucinate</a>, 2025.</li>
                <li>R. Eldan, Y. Li, <a href="https://arxiv.org/abs/2305.07759">TinyStories: How Small Can Language Models Be and Still Speak Coherent English?</a>, 2023.</li>
            </ul>
        </>
    )
}

export default Llm
