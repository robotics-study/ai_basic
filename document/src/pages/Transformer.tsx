import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import TransformerLab from "../views/TransformerLab"
import python from "../../../python/ai/attention/transformer.py?raw"
import typescript from "../engine/transformer.ts?raw"

const Transformer = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                The transformer is a sequence model without recurrence, in which positions exchange information only through attention (Vaswani et
                al., 2017). This page describes the decoder-only form used by language models: masked multi-head self-attention and a position-wise
                feed-forward network, each with a residual connection and layer normalisation. The model is trained on the same corpus as the LSTM
                of the previous section and compared with it.
            </p>} ko={<p>
                Transformer는 recurrence가 없는 sequence 모델로, 각 위치는 attention을 통해서만 정보를 교환한다(Vaswani et al., 2017). 이
                페이지에서는 language model에 쓰이는 decoder-only 형태를 다룬다. 이 구조는 masked multi-head self-attention과 position-wise
                feed-forward network로 이루어지며, 각각에 residual connection과 layer normalization이 적용된다. 앞에서 다룬 LSTM과 같은
                corpus로 학습하여 비교한다.
            </p>}/>

            <h2>{t("Input Representation", "입력 표현")}</h2>
            <T en={<p>
                Each token is represented by a learned vector, to which a learned vector for its position is added:
            </p>} ko={<p>
                각 token은 학습되는 벡터로 표현되며, 여기에 위치에 해당하는 학습 벡터를 더한다.
            </p>}/>
            <Equation x="x_i^{(0)} = E_{w_i} + P_i" terms={[
                ["w_i", t("token at position i; a character on this page", "위치 i의 token. 이 페이지에서는 글자")],
                ["E", t("token embedding matrix", "token embedding 행렬")],
                ["P_i", t("new term: position embedding of position i", "새로 추가된 항. 위치 i의 position embedding")],
                ["x_i^{(0)}", t("input to the first block, a vector of dimension d = 96", "첫 block의 입력. 차원 d = 96인 벡터")],
            ]}/>
            <T en={<p>
                The position embedding is necessary because attention is a sum over a set. If two earlier positions are exchanged, their keys and
                values are exchanged as well, and the sum in the next section is unchanged. A single attention layer without position embeddings
                therefore cannot distinguish “abc” from “bac” when it predicts the following character.
            </p>} ko={<p>
                Attention은 집합에 대한 합이므로 position embedding이 필요하다. 앞선 두 위치를 맞바꾸면 key와 value도 함께 바뀌고, 다음 절의 합은
                변하지 않는다. 따라서 position embedding이 없는 attention layer 하나는 다음 글자를 예측할 때 “abc”와 “bac”을 구별할 수 없다.
            </p>}/>

            <h2>Masked Self-Attention</h2>
            <T en={<p>
                Queries, keys and values are all computed from the same sequence. For next-token prediction, position <M x="i"/> must not access
                later positions, so the sum is restricted to <M x="j \le i"/>:
            </p>} ko={<p>
                Query, key, value를 모두 같은 sequence에서 계산한다. 다음 token을 예측할 때 위치 <M x="i"/>는 이후의 위치를 참조할 수 없으므로
                합을 <M x="j \le i"/>로 제한한다.
            </p>}/>
            <Equation x="\begin{aligned} A &= \operatorname{softmax}\!\left( \frac{Q K^{\top}}{\sqrt{d_h}} + M \right), \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases} \\ \operatorname{head}(X) &= A V, \qquad Q = X W_q,\; K = X W_k,\; V = X W_v \end{aligned}" terms={[
                ["X", t("matrix with one row per position", "위치마다 한 행을 갖는 행렬")],
                ["Q, K, V", t("queries, keys and values, one row per position", "query, key, value. 위치마다 한 행")],
                ["W_q, W_k, W_v", t("learned projection matrices of the head", "head마다 학습되는 projection 행렬")],
                ["d_h", t("dimension of a head, 24 on this page", "head의 차원. 이 페이지에서는 24")],
                ["M", t("new term: causal mask", "새로 추가된 항. causal mask")],
                ["A_{ij}", t("weight with which position i attends to position j; each row sums to 1", "위치 i가 위치 j를 참조하는 weight. 각 행의 합은 1이다")],
            ]}/>
            <T en={<p>
                Because of the mask, the output at position <M x="i"/> depends only on the first <M x="i"/> tokens. One forward pass over a
                sequence of length <M x="n"/> therefore yields <M x="n"/> valid predictions, and all of them are used in training.
            </p>} ko={<p>
                Mask가 있으므로 위치 <M x="i"/>의 출력은 처음 <M x="i"/>개 token에만 의존한다. 따라서 길이 <M x="n"/>인 sequence를 한 번
                계산하면 유효한 예측 <M x="n"/>개를 얻으며, 학습에 모두 사용한다.
            </p>}/>

            <h2>Multi-Head Attention</h2>
            <T en={<p>
                A single head produces one weighted average per position. Several heads with separate projections operate in parallel, and their
                outputs are concatenated and projected:
            </p>} ko={<p>
                Head 하나는 위치마다 하나의 가중평균을 만든다. 서로 다른 projection을 갖는 여러 head를 병렬로 계산하고, 그 출력을 이어 붙인 뒤
                다시 projection한다.
            </p>}/>
            <Equation x="\operatorname{MHA}(X) = \big[\, \operatorname{head}_1(X);\; \dots;\; \operatorname{head}_H(X) \,\big]\, W_o, \qquad d_h = d / H" terms={[
                ["\\operatorname{head}_h", t("h-th head, with its own projections", "고유한 projection을 갖는 h번째 head")],
                ["H", t("number of heads, 4 on this page", "head의 수. 이 페이지에서는 4")],
                ["W_o", t("output projection, d × d", "출력 projection. d × d")],
                ["d", t("dimension of the model, 96", "모델의 차원. 96")],
                ["d_h", t("dimension of a head", "head의 차원")],
            ]}/>
            <T en={<p>
                Since <M x="d_h = d/H"/>, the number of parameters, <M x="4d^2"/>, does not depend on the number of heads.
            </p>} ko={<p>
                <M x="d_h = d/H"/>이므로 파라미터 수 <M x="4d^2"/>은 head의 수와 무관하다.
            </p>}/>

            <h2>{t("The Block", "Block의 구성")}</h2>
            <T en={<p>
                A block applies attention and then a feed-forward network that acts on each position separately. Both are added to their input:
            </p>} ko={<p>
                Block은 attention을 적용한 뒤, 각 위치에 독립적으로 작용하는 feed-forward network를 적용한다. 두 결과는 각각의 입력에 더해진다.
            </p>}/>
            <Equation x="\begin{aligned} X' &= X + \operatorname{MHA}(\operatorname{LN}(X)) \\ X'' &= X' + \operatorname{FFN}(\operatorname{LN}(X')), \qquad \operatorname{FFN}(z) = W_2 \max(0,\, W_1 z + b_1) + b_2 \\ \operatorname{LN}(z) &= g \odot \frac{z - \mu(z)}{\sqrt{\sigma^2(z) + \epsilon}} + b \end{aligned}" terms={[
                ["X, X', X''", t("input of the block, after attention, and output", "block의 입력, attention 이후, 출력")],
                ["\\operatorname{MHA}", t("multi-head attention", "multi-head attention")],
                ["\\operatorname{FFN}", t("feed-forward network with 4d = 384 hidden units", "hidden unit이 4d = 384개인 feed-forward network")],
                ["W_1, W_2, b_1, b_2", t("weights and biases of the feed-forward network", "feed-forward network의 weight와 bias")],
                ["\\operatorname{LN}", t("layer normalisation, applied to each position", "위치마다 적용되는 layer normalization")],
                ["\\mu, \\sigma^2", t("mean and variance over the components of z", "z의 성분에 대한 평균과 분산")],
                ["g, b", t("learned gain and bias", "학습되는 gain과 bias")],
                ["\\epsilon", t("small constant, 10⁻⁵", "작은 상수. 10⁻⁵")],
                ["\\odot", t("element-wise product", "element-wise product")],
            ]}/>
            <T en={<ul>
                <li><strong>Residual connection</strong> (He et al., 2015). The derivative of <M x="X'"/> with respect to <M x="X"/> contains the
                    identity, so the gradient reaches the first block without passing through every matrix product.</li>
                <li><strong>Layer normalisation</strong> (Ba et al., 2016). It keeps the scale of the inputs to each sublayer constant. The
                    original transformer normalised after the addition. Normalising before the sublayer, as here, makes training more stable
                    (Xiong et al., 2020).</li>
                <li><strong>Feed-forward network.</strong> Attention with fixed weights is linear in the values. The feed-forward network provides
                    a non-linear transformation of each position and contains about two thirds of the parameters of a block.</li>
            </ul>} ko={<ul>
                <li><strong>Residual connection</strong>(He et al., 2015). <M x="X"/>에 대한 <M x="X'"/>의 미분에 identity가 포함되므로, gradient가
                    모든 행렬 곱을 거치지 않고 첫 block에 도달한다.</li>
                <li><strong>Layer normalization</strong>(Ba et al., 2016). 각 sublayer에 들어가는 입력의 크기를 일정하게 유지한다. 최초의
                    transformer는 덧셈 이후에 normalization을 적용했다. 이 페이지처럼 sublayer 이전에 normalization을 적용하면 학습이 더 안정적이다(Xiong
                    et al., 2020).</li>
                <li><strong>Feed-forward network.</strong> Weight가 고정되면 attention은 value에 대해 선형이다. Feed-forward network는 각 위치에
                    비선형 변환을 제공하며, block 파라미터의 약 3분의 2를 차지한다.</li>
            </ul>}/>

            <Algorithm code={`def transformer(w₁, …, wₙ):
    X ← token embeddings + position embeddings     # 1
    for each block:
        Z ← LayerNorm(X)
        for each head:
            Q, K, V ← Z W_q, Z W_k, Z W_v
            A ← softmax(Q Kᵀ / √d_h + M)           # 2
            head ← A V
        X ← X + concat(heads) W_o                  # 3
        X ← X + FFN(LayerNorm(X))                  # 4
    return LayerNorm(X) Vᵀ_out + c                 # 5`} steps={[
                {
                    en: "Attention does not depend on the order of its inputs, so the position is added to the token embedding.",
                    ko: "Attention은 입력의 순서에 의존하지 않으므로 token embedding에 위치 정보를 더한다.",
                },
                {
                    en: "The causal mask M sets the scores of later positions to −∞, which gives them zero weight.",
                    ko: "Causal mask M은 뒤에 오는 위치의 score를 −∞로 만들어 weight가 0이 되게 한다.",
                },
                {
                    en: "The outputs of all heads are concatenated, projected and added to the residual stream.",
                    ko: "모든 head의 출력을 이어 붙이고 projection한 뒤 residual connection으로 더한다.",
                },
                {
                    en: "The feed-forward network is applied to every position separately.",
                    ko: "Feed-forward network는 위치마다 따로 적용한다.",
                },
                {
                    en: "Row i contains the logits of token i + 1.",
                    ko: "i번째 행은 i + 1번째 token의 logit이다.",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                The model has three blocks with four heads each and predicts the next character. Figure 1 shows one block, and selecting an entry
                of a head displays the computation of its weight.
            </p>} ko={<p>
                모델은 head가 네 개인 block 세 개로 이루어지며 다음 글자를 예측한다. 그림 1은 block 하나를 나타내고, head의 한 칸을 선택하면
                weight의 계산식이 표시된다.
            </p>}/>
            <TransformerLab/>

            <h2>{t("Comparison with the LSTM", "LSTM과의 비교")}</h2>
            <T en={<p>
                Both models were trained for 6,000 steps on windows of 160 characters from the same text, with the same batch size, optimiser and
                learning-rate schedule. The transformer has 356,482 parameters and the LSTM 306,722. The held-out loss is 0.821 nats per character
                for the transformer and 0.845 for the LSTM. Table 1 reports the loss on 2,000 held-out characters when the model may read only the
                preceding <M x="k"/> characters.
            </p>} ko={<p>
                두 모델 모두 같은 글에서 추출한 길이 160의 구간으로 6,000 step 학습했으며, batch size, optimizer, learning rate schedule이 같다.
                파라미터 수는 transformer가 356,482개, LSTM이 306,722개이다. 학습에 사용하지 않은 글에서의 loss는 글자당 transformer가 0.821 nat,
                LSTM이 0.845 nat이다. 표 1은 모델의 입력을 직전 <M x="k"/>글자로 제한했을 때, 학습에 사용하지 않은 글자 2,000개에서 측정한 loss이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Loss (nats per character) by length of the available context", "표 1. 사용할 수 있는 context의 길이에 따른 loss(글자당 nat)")}</caption>
                <thead><tr><th>k</th><th>5</th><th>10</th><th>20</th><th>40</th><th>80</th><th>160</th></tr></thead>
                <tbody>
                    <tr><th>LSTM</th><td>1.164</td><td>0.907</td><td>0.825</td><td>0.785</td><td>0.777</td><td>0.774</td></tr>
                    <tr><th>Transformer</th><td>1.115</td><td>0.878</td><td>0.806</td><td>0.764</td><td>0.747</td><td>0.748</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The transformer has a lower loss at every length. When the context grows from 40 to 80 characters, its loss decreases by 0.017 and
                that of the LSTM by 0.008. Neither model gains measurably beyond 80 characters. These values are lower than the average held-out
                loss because the average includes characters at the beginning of each window, where little context is available. The transformer
                has 16% more parameters and each model was trained with one random seed, so small differences should not be over-interpreted.
            </p>} ko={<p>
                모든 길이에서 transformer의 loss가 더 작다. Context가 40글자에서 80글자로 늘어날 때 transformer의 loss는 0.017, LSTM의 loss는
                0.008 감소한다. 두 모델 모두 80글자를 넘는 context에서는 loss가 뚜렷하게 줄지 않는다. 표의 값이 평균 loss보다 작은 이유는, 평균에는 context가 거의 없는
                구간 앞부분의 글자도 포함되기 때문이다. Transformer의 파라미터가 16% 더 많고 각 모델은 하나의 random seed로 학습했으므로, 작은 차이에 큰 의미를 둘 수 없다.
            </p>}/>

            <h2>{t("Computational Complexity", "계산 복잡도")}</h2>
            <table>
                <caption>{t("Table 2. Cost of one layer for sequence length n and dimension d", "표 2. sequence 길이 n, 차원 d에 대한 layer 하나의 비용")}</caption>
                <thead><tr><th/><th>{t("operations", "연산량")}</th><th>{t("sequential steps", "순차 연산 수")}</th><th>{t("path between two positions", "두 위치 사이의 경로")}</th></tr></thead>
                <tbody>
                    <tr><th>Recurrent</th><td><M x="O(n d^2)"/></td><td><M x="O(n)"/></td><td><M x="O(n)"/></td></tr>
                    <tr><th>Self-attention</th><td><M x="O(n^2 d + n d^2)"/></td><td><M x="O(1)"/></td><td><M x="O(1)"/></td></tr>
                </tbody>
            </table>
            <T en={<p>
                Self-attention can be computed for all positions in parallel, and any two positions are connected directly. In exchange, the number
                of scores grows quadratically with the length of the sequence.
            </p>} ko={<p>
                Self-attention은 모든 위치를 병렬로 계산할 수 있고, 임의의 두 위치가 직접 연결된다. 그 대신 score의 수는 sequence 길이의 제곱에 비례한다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                Learned position embeddings are defined only up to the training length, so this model cannot process more than 160
                characters. Attention is quadratic in length. A model with characters as tokens also needs many positions for a short
                text. Large language models modify these components, and the next page discusses the changes.
            </p>} ko={<p>
                학습되는 position embedding은 학습에 사용한 길이까지만 정의되므로, 이 모델은 160글자를 넘는 글을 처리할 수 없다. Attention의 계산량은 길이의 제곱에
                비례한다. 또한 글자를 token으로 사용하면 짧은 글에도 많은 위치가 필요하다. LLM은 이러한 구성 요소를 수정하며, 다음 페이지에서 그 내용을 다룬다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/attention/transformer.py", code: python}, {path: "document/src/engine/transformer.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>A. Vaswani et al., <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, 2017.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, 2015.</li>
                <li>J. L. Ba, J. R. Kiros, G. E. Hinton, <a href="https://arxiv.org/abs/1607.06450">Layer Normalization</a>, 2016.</li>
                <li>R. Xiong et al., <a href="https://arxiv.org/abs/2002.04745">On Layer Normalization in the Transformer Architecture</a>, 2020.</li>
            </ul>
        </>
    )
}

export default Transformer
