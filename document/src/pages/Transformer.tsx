import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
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
                feed-forward network, each with a residual connection and layer normalization. The model is trained on the same corpus as the LSTM
                of the previous section and compared with it.
            </p>} ko={<p>
                Transformer는 recurrence가 없는 sequence 모델로, 각 위치는 attention을 통해서만 정보를 교환한다(Vaswani et al., 2017). 이
                페이지에서는 language model에 쓰이는 decoder-only 형태를 다룬다. 이 구조는 masked multi-head self-attention과 position-wise
                feed-forward network로 이루어지며, 각각에 residual connection과 layer normalization이 적용된다. 앞에서 다룬 LSTM과 같은
                corpus로 학습하여 비교한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given a sequence of tokens <M x="w_1, \dots, w_n"/> from a finite vocabulary, the model must return, for every
                position <M x="i"/>, a distribution over the next token <M x="w_{i+1}"/> that depends on <M x="w_1, \dots, w_i"/> only. An LSTM solves
                this problem with a state that is updated once per token. Two properties of that solution are limiting. The <M x="n"/> updates
                must be computed one after another, even in training where the whole sequence is known. Information from
                position <M x="j"/> reaches position <M x="i"/> only through <M x="i-j"/> updates of a state of fixed size. The transformer keeps one
                vector per position and lets every position read all earlier ones directly.
            </p>} ko={<p>
                유한한 vocabulary의 token sequence <M x="w_1, \dots, w_n"/>이 주어졌을 때, 모델은 모든 위치 <M x="i"/>에서 다음
                token <M x="w_{i+1}"/>의 분포를 출력해야 하며, 이 분포는 <M x="w_1, \dots, w_i"/>에만 의존해야 한다. LSTM은 token마다 한 번 갱신되는
                state로 이 문제를 푼다. 이 방법에는 두 가지 제한이 있다. 첫째, sequence 전체를 이미 알고 있는 학습에서도 <M x="n"/>번의 갱신을 차례로
                계산해야 한다. 둘째, 위치 <M x="j"/>의 정보는 크기가 고정된 state를 <M x="i-j"/>번 갱신해야 위치 <M x="i"/>에 도달한다. Transformer는
                위치마다 벡터를 하나씩 유지하고, 각 위치가 앞의 모든 위치를 직접 참조하게 한다.
            </p>}/>

            <h2>Masked Self-Attention</h2>
            <T en={<p>
                Attention was defined on the previous page for queries and keys from two different sequences. In self-attention, queries, keys and
                values are all computed from the same sequence. The vectors of the <M x="n"/> positions form the rows of a matrix <M x="X"/>. For
                next-token prediction, position <M x="i"/> must not access later positions, so the sum is restricted to <M x="j \le i"/>:
            </p>} ko={<p>
                앞 페이지에서는 query와 key가 서로 다른 sequence에서 나오는 attention을 정의했다. Self-attention에서는 query, key, value를 모두
                같은 sequence에서 계산한다. <M x="n"/>개 위치의 벡터를 행으로 쌓은 행렬을 <M x="X"/>라 하자. 다음 token을 예측할 때
                위치 <M x="i"/>는 이후의 위치를 참조할 수 없으므로 합을 <M x="j \le i"/>로 제한한다.
            </p>}/>
            <Equation x="\begin{aligned} A &= \operatorname{softmax}\!\left( \frac{Q K^{\top}}{\sqrt{d_h}} + M \right), \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases} \\ \operatorname{head}(X) &= A V, \qquad Q = X W_q,\; K = X W_k,\; V = X W_v \end{aligned}" terms={[
                ["X", t("matrix with one row per position, n × d", "위치마다 한 행을 갖는 행렬. n × d")],
                ["n, d", t("sequence length and dimension of the model", "sequence 길이와 모델의 차원")],
                ["Q, K, V", t("queries, keys and values, one row per position, n × dₕ each", "query, key, value. 위치마다 한 행이며 각각 n × dₕ")],
                ["W_q, W_k, W_v", t("learned projection matrices of the head, d × dₕ", "head마다 학습되는 projection 행렬. d × dₕ")],
                ["d_h", t("dimension of a head, 24 on this page", "head의 차원. 이 페이지에서는 24")],
                ["M", t("new term: causal mask, n × n", "새로 추가된 항. causal mask. n × n")],
                ["A_{ij}", t("weight with which position i attends to position j; the softmax acts on each row, so each row sums to 1", "위치 i가 위치 j를 참조하는 weight. Softmax를 행마다 적용하므로 각 행의 합은 1이다")],
            ]}/>
            <T en={<p>
                The product <M x="Q K^{\top}"/> is <M x="n \times n"/> and contains the score of every pair of positions. Adding{" "}
                <M x="-\infty"/> before the softmax gives a weight of exactly zero, since <M x="e^{-\infty} = 0"/>, and the remaining weights of the
                row still sum to 1. Setting weights to zero after the softmax would not preserve this sum. Because of the mask, the output at
                position <M x="i"/> depends only on the first <M x="i"/> tokens. One forward pass over a sequence of length <M x="n"/> therefore yields{" "}
                <M x="n"/> valid predictions, and all of them are used in training.
            </p>} ko={<p>
                곱 <M x="Q K^{\top}"/>은 <M x="n \times n"/> 행렬이며 모든 위치 쌍의 score를 담는다. Softmax 이전에 <M x="-\infty"/>를
                더하면 <M x="e^{-\infty} = 0"/>이므로 weight가 정확히 0이 되고, 그 행의 나머지 weight의 합은 여전히 1이다. Softmax 이후에 weight를 0으로 바꾸면
                이 합이 유지되지 않는다. Mask가 있으므로 위치 <M x="i"/>의 출력은 처음 <M x="i"/>개 token에만 의존한다. 따라서
                길이 <M x="n"/>인 sequence를 한 번 계산하면 유효한 예측 <M x="n"/>개를 얻으며, 학습에 모두 사용한다.
            </p>}/>

            <Example title={t("masked self-attention with three tokens", "token 세 개의 masked self-attention")}>
                <T en={<p>
                    Let <M x="d = d_h = 2"/>, let all three projections be the identity, and let the tokens a, b, c have the
                    vectors <M x="(1,0)"/>, <M x="(0,1)"/>, <M x="(1,1)"/>. For the sequence “abc”, <M x="Q = K = V = X"/> and
                </p>} ko={<p>
                    <M x="d = d_h = 2"/>이고 세 projection이 모두 identity이며, token a, b, c의 벡터가{" "}
                    <M x="(1,0)"/>, <M x="(0,1)"/>, <M x="(1,1)"/>이라 하자. Sequence “abc”에서는 <M x="Q = K = V = X"/>이고 다음과 같다.
                </p>}/>
                <Equation x="\begin{gathered} \frac{X X^{\top}}{\sqrt 2} = \begin{pmatrix} 0.707 & 0 & 0.707 \\ 0 & 0.707 & 0.707 \\ 0.707 & 0.707 & 1.414 \end{pmatrix}, \\[6pt] A = \begin{pmatrix} 1 & 0 & 0 \\ 0.330 & 0.670 & 0 \\ 0.248 & 0.248 & 0.503 \end{pmatrix}, \quad A X = \begin{pmatrix} 1 & 0 \\ 0.330 & 0.670 \\ 0.752 & 0.752 \end{pmatrix} \end{gathered}" terms={[
                    ["X", t("the three token vectors as rows", "세 token 벡터를 행으로 쌓은 행렬")],
                    ["A", t("softmax of each row over the entries with j ≤ i", "각 행에서 j ≤ i인 성분에 대한 softmax")],
                    ["A X", t("output of the head, since V = X", "head의 출력. V = X이므로 A X이다")],
                ]}/>
                <T en={<p>
                    The second row compares the scores 0 and 0.707, so its weights are <M x="1 / (1 + e^{0.707}) = 0.330"/> and 0.670. The third row
                    has the exponentials <M x="e^{0.707} = 2.028"/> twice and <M x="e^{1.414} = 4.113"/>, with sum 8.170, which gives 0.248, 0.248 and
                    0.503. For the sequence “bac” the first two rows of <M x="X"/> are exchanged, the third row of <M x="A"/> is unchanged, and the last
                    output is again <M x="(0.752, 0.752)"/>.
                </p>} ko={<p>
                    둘째 행은 score 0과 0.707을 비교하므로 weight는 <M x="1 / (1 + e^{0.707}) = 0.330"/>과 0.670이다. 셋째 행의 지수
                    값은 <M x="e^{0.707} = 2.028"/> 두 개와 <M x="e^{1.414} = 4.113"/>이고 합은 8.170이다. 따라서 weight는 0.248, 0.248, 0.503이다.
                    Sequence가 “bac”이면 <M x="X"/>의 처음 두 행이 바뀌지만 <M x="A"/>의 셋째 행은 그대로이고, 마지막 출력도 다시{" "}
                    <M x="(0.752, 0.752)"/>이다.
                </p>}/>
            </Example>

            <h2>{t("Position Information", "위치 정보")}</h2>
            <T en={<p>
                The example shows that the last output does not depend on the order of the earlier tokens. This holds for every choice of the
                projections.
            </p>} ko={<p>
                위 예제에서 마지막 출력은 앞선 token의 순서에 의존하지 않는다. 이 성질은 projection을 어떻게 정하든 성립한다.
            </p>}/>
            <Theorem title={t("permutation equivariance", "permutation equivariance")}>
                <T en={<p>
                    Let <M x="\Pi"/> be an <M x="n \times n"/> permutation matrix. Self-attention without mask satisfies{" "}
                    <M x="\operatorname{head}(\Pi X) = \Pi \operatorname{head}(X)"/>. With the causal mask, row <M x="n"/> of{" "}
                    <M x="\operatorname{head}(X)"/> does not change when the rows <M x="1, \dots, n-1"/> of <M x="X"/> are permuted.
                </p>} ko={<p>
                    <M x="\Pi"/>를 <M x="n \times n"/> permutation 행렬이라 하자. Mask가 없는 self-attention은{" "}
                    <M x="\operatorname{head}(\Pi X) = \Pi \operatorname{head}(X)"/>를 만족한다. Causal mask가 있을
                    때, <M x="X"/>의 행 <M x="1, \dots, n-1"/>을 서로 바꾸어도 <M x="\operatorname{head}(X)"/>의 행 <M x="n"/>은 변하지 않는다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Replacing <M x="X"/> by <M x="\Pi X"/> replaces <M x="Q, K, V"/> by <M x="\Pi Q, \Pi K, \Pi V"/>, so the score matrix
                    becomes <M x="\Pi Q K^{\top} \Pi^{\top} / \sqrt{d_h}"/>. Its rows and columns are permuted in the same way. A row-wise softmax commutes
                    with both permutations, because the normalizing sum of a row does not depend on the order of its terms. The weights are
                    therefore <M x="\Pi A \Pi^{\top}"/>, and the output is <M x="\Pi A \Pi^{\top} \Pi V = \Pi A V"/>, since{" "}
                    <M x="\Pi^{\top} \Pi = I"/>. For the second claim, row <M x="n"/> of the mask is zero, so the last output is{" "}
                    <M x="\sum_{j \le n} A_{nj} v_j"/> with <M x="A_{nj} \propto \exp(q_n^{\top} k_j / \sqrt{d_h})"/>. Permuting the earlier positions leaves{" "}
                    <M x="q_n"/> unchanged and reorders the terms of the two sums.
                </p>} ko={<p>
                    <M x="X"/>를 <M x="\Pi X"/>로 바꾸면 <M x="Q, K, V"/>는 <M x="\Pi Q, \Pi K, \Pi V"/>가 되고, score
                    행렬은 <M x="\Pi Q K^{\top} \Pi^{\top} / \sqrt{d_h}"/>가 된다. 즉 행과 열이 같은 방식으로 바뀐다. 한 행의 normalization에 쓰는 합은 항의 순서와
                    무관하므로, 행별 softmax는 두 permutation과 교환된다. 따라서 weight는 <M x="\Pi A \Pi^{\top}"/>이고,{" "}
                    <M x="\Pi^{\top} \Pi = I"/>이므로 출력은 <M x="\Pi A \Pi^{\top} \Pi V = \Pi A V"/>이다. 둘째 명제에서는 mask의
                    행 <M x="n"/>이 모두 0이므로 마지막 출력은 <M x="\sum_{j \le n} A_{nj} v_j"/>이고{" "}
                    <M x="A_{nj} \propto \exp(q_n^{\top} k_j / \sqrt{d_h})"/>이다. 앞선 위치를 서로 바꾸면 <M x="q_n"/>은 그대로이고 두 합에서 항의 순서만 바뀐다.
                </p>}/>
            </Proof>
            <T en={<p>
                A single attention layer therefore cannot distinguish “abc” from “bac” when it predicts the following character, and the position
                has to be supplied separately. The model on this page adds a learned vector for each position to the token embedding:
            </p>} ko={<p>
                따라서 attention layer 하나는 다음 글자를 예측할 때 “abc”와 “bac”을 구별할 수 없으며, 위치 정보를 따로 주어야 한다. 이 페이지의 모델은
                token embedding에 위치마다 학습되는 벡터를 더한다.
            </p>}/>
            <Equation x="x_i^{(0)} = E_{w_i} + P_i" terms={[
                ["w_i", t("token at position i; a character on this page", "위치 i의 token. 이 페이지에서는 글자")],
                ["E", t("token embedding matrix, 34 × 96", "token embedding 행렬. 34 × 96")],
                ["P_i", t("new term: position embedding of position i, a row of a learned 160 × 96 matrix", "새로 추가된 항. 위치 i의 position embedding. 학습되는 160 × 96 행렬의 한 행")],
                ["x_i^{(0)}", t("input to the first block, a vector of dimension d = 96", "첫 block의 입력. 차원 d = 96인 벡터")],
            ]}/>
            <T en={<p>
                In the example, adding <M x="P_1 = P_3 = (0, 0)"/> and <M x="P_2 = (1, 0)"/> changes the last output for “abc”
                to <M x="(1, 0.802)"/> and for “bac” to <M x="(1.203, 0.599)"/>, so the two orders are distinguished. A learned table is defined only for the
                positions that occur in training. The following three constructions are defined for every position.
            </p>} ko={<p>
                앞의 예제에 <M x="P_1 = P_3 = (0, 0)"/>, <M x="P_2 = (1, 0)"/>을 더하면 마지막 출력은 “abc”에서 <M x="(1, 0.802)"/>, “bac”에서{" "}
                <M x="(1.203, 0.599)"/>가 되어 두 순서가 구별된다. 학습되는 표는 학습에 나온 위치에서만 정의된다. 아래의 세 방법은 모든 위치에서 정의된다.
            </p>}/>

            <h3>{t("Sinusoidal encoding", "Sinusoidal encoding")}</h3>
            <T en={<p>
                Vaswani et al. (2017) used fixed vectors whose components are sines and cosines of the position at <M x="d/2"/> frequencies:
            </p>} ko={<p>
                Vaswani et al.(2017)은 <M x="d/2"/>개의 frequency에서 위치의 sine과 cosine을 성분으로 갖는 고정된 벡터를 썼다.
            </p>}/>
            <Equation x="P_{m,\,2i} = \sin(\omega_i m), \qquad P_{m,\,2i+1} = \cos(\omega_i m), \qquad \omega_i = 10000^{-2i/d}, \quad i = 0, \dots, d/2 - 1" terms={[
                ["P_{m,\\,k}", t("component k of the encoding of position m", "위치 m의 encoding의 k번째 성분")],
                ["\\omega_i", t("new term: angular frequency of pair i; the wavelength 2π/ω_i grows geometrically with i, starting at 2π positions", "새로 추가된 항. i번째 쌍의 angular frequency. 파장 2π/ω_i는 2π에서 시작하여 i에 따라 기하급수적으로 커진다")],
                ["d", t("dimension of the model", "모델의 차원")],
            ]}/>
            <Theorem title={t("shift property", "shift 성질")}>
                <T en={<p>
                    For every offset <M x="k"/> there is a matrix <M x="T_k"/> that does not depend on <M x="m"/> such that{" "}
                    <M x="P_{m+k} = T_k P_m"/> for all <M x="m"/>. Moreover{" "}
                    <M x="P_m^{\top} P_{m+k} = \sum_i \cos(\omega_i k)"/>, which depends on the offset only.
                </p>} ko={<p>
                    모든 offset <M x="k"/>에 대해 <M x="m"/>에 의존하지 않는 행렬 <M x="T_k"/>가 존재하여, 모든 <M x="m"/>에서{" "}
                    <M x="P_{m+k} = T_k P_m"/>이 성립한다. 또한 <M x="P_m^{\top} P_{m+k} = \sum_i \cos(\omega_i k)"/>이며, 이 값은 offset에만 의존한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>For one pair of components the addition formulas of sine and cosine give</p>}
                   ko={<p>성분 한 쌍에 sine과 cosine의 덧셈정리를 적용하면 다음을 얻는다.</p>}/>
                <Equation x="\begin{pmatrix} \sin \omega_i(m+k) \\ \cos \omega_i(m+k) \end{pmatrix} = \begin{pmatrix} \cos \omega_i k & \sin \omega_i k \\ -\sin \omega_i k & \cos \omega_i k \end{pmatrix} \begin{pmatrix} \sin \omega_i m \\ \cos \omega_i m \end{pmatrix}" terms={[
                    ["m, k", t("position and offset", "위치와 offset")],
                    ["\\omega_i", t("angular frequency of the pair", "이 쌍의 angular frequency")],
                ]}/>
                <T en={<p>
                    The <M x="2 \times 2"/> matrix contains <M x="k"/> but not <M x="m"/>. Placing these matrices on the diagonal
                    yields <M x="T_k"/>. For the inner product,{" "}
                    <M x="\sin \alpha \sin \beta + \cos \alpha \cos \beta = \cos(\alpha - \beta)"/> with <M x="\alpha = \omega_i m"/> and{" "}
                    <M x="\beta = \omega_i (m+k)"/> gives <M x="\cos \omega_i k"/> for each pair, and the pairs are summed.
                </p>} ko={<p>
                    이 <M x="2 \times 2"/> 행렬에는 <M x="k"/>만 있고 <M x="m"/>은 없다. 이 행렬들을 대각선에 놓으면 <M x="T_k"/>가 된다. 내적은{" "}
                    <M x="\sin \alpha \sin \beta + \cos \alpha \cos \beta = \cos(\alpha - \beta)"/>에 <M x="\alpha = \omega_i m"/>,{" "}
                    <M x="\beta = \omega_i (m+k)"/>를 대입하면 쌍마다 <M x="\cos \omega_i k"/>가 되고, 이를 모든 쌍에 대해 더한다.
                </p>}/>
            </Proof>
            <T en={<p>
                For <M x="d = 4"/> the frequencies are 1 and 0.01, so <M x="P_1 = (0.841, 0.540, 0.010, 1.000)"/> and{" "}
                <M x="P_3 = (0.141, -0.990, 0.030, 1.000)"/>. Their inner product is{" "}
                <M x="\cos 2 + \cos 0.02 = 0.584"/>, and <M x="P_{11}^{\top} P_{13}"/> has the same value. The authors chose this encoding because a linear
                projection can express a fixed offset. The property concerns <M x="P"/> alone. After <M x="P"/> is added to the token embedding, the
                score <M x="(E_{w_m} + P_m)^{\top} W_q W_k^{\top} (E_{w_n} + P_n)"/> also contains the products of tokens with absolute positions.
            </p>} ko={<p>
                <M x="d = 4"/>이면 frequency는 1과 0.01이므로 <M x="P_1 = (0.841, 0.540, 0.010, 1.000)"/>,{" "}
                <M x="P_3 = (0.141, -0.990, 0.030, 1.000)"/>이다. 두 벡터의 내적은 <M x="\cos 2 + \cos 0.02 = 0.584"/>이고,{" "}
                <M x="P_{11}^{\top} P_{13}"/>도 같은 값이다. 저자들은 고정된 offset을 linear projection으로 나타낼 수 있다는 이유로 이 encoding을 선택했다. 이 성질은{" "}
                <M x="P"/>만의 성질이다. <M x="P"/>를 token embedding에 더하면 score{" "}
                <M x="(E_{w_m} + P_m)^{\top} W_q W_k^{\top} (E_{w_n} + P_n)"/>에는 token과 절대 위치의 곱도 들어간다.
            </p>}/>

            <h3>{t("Rotary position embedding", "Rotary position embedding")}</h3>
            <T en={<p>
                The rotary position embedding (RoPE) makes the score itself a function of the offset (Su et al., 2021). Nothing is added to the input.
                Instead, each pair of components of the query at position <M x="m"/> and of the key at position <M x="n"/> is rotated by an angle
                proportional to the position.
            </p>} ko={<p>
                Rotary position embedding(RoPE)은 score 자체를 offset의 함수로 만든다(Su et al., 2021). 입력에는 아무것도 더하지 않는다. 대신
                위치 <M x="m"/>의 query와 위치 <M x="n"/>의 key에서 성분을 두 개씩 짝지어, 위치에 비례하는 각도로 회전시킨다.
            </p>}/>
            <Theorem title={t("relative position", "상대 위치")}>
                <T en={<p>
                    Let <M x="R_m"/> be the block-diagonal matrix that rotates pair <M x="i"/> by the angle <M x="m \theta_i"/>. Then for all
                    vectors <M x="q, k"/> and positions <M x="m, n"/>
                </p>} ko={<p>
                    <M x="i"/>번째 쌍을 각도 <M x="m \theta_i"/>만큼 회전시키는 block-diagonal 행렬을 <M x="R_m"/>이라 하자. 모든
                    벡터 <M x="q, k"/>와 위치 <M x="m, n"/>에 대해 다음이 성립한다.
                </p>}/>
                <Equation x="(R_m q)^{\top} (R_n k) = q^{\top} R_{n-m}\, k = \sum_{i} \big[ (q_i \cdot k_i) \cos\big((n-m)\theta_i\big) - (q_i \times k_i) \sin\big((n-m)\theta_i\big) \big]" terms={[
                    ["R_m", t("new term: rotation applied at position m", "새로 추가된 항. 위치 m에서 적용하는 회전")],
                    ["q_i, k_i", t("i-th pair of components of q and k, vectors in the plane", "q와 k의 i번째 성분 쌍. 평면 벡터")],
                    ["q_i \\times k_i", <T en={<>signed area q<sub>i,1</sub> k<sub>i,2</sub> − q<sub>i,2</sub> k<sub>i,1</sub></>} ko={<>부호가 있는 넓이 q<sub>i,1</sub> k<sub>i,2</sub> − q<sub>i,2</sub> k<sub>i,1</sub></>}/>],
                    ["\\theta_i", t("angular frequency of pair i", "i번째 쌍의 angular frequency")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    A rotation is orthogonal, so the transpose of the rotation by <M x="m\theta_i"/> is the rotation by <M x="-m\theta_i"/>. Rotations in the
                    same plane compose by adding their angles. Hence <M x="R_m^{\top} R_n = R_{-m} R_n = R_{n-m}"/>, and{" "}
                    <M x="(R_m q)^{\top} R_n k = q^{\top} R_m^{\top} R_n k = q^{\top} R_{n-m} k"/>. For one pair with{" "}
                    <M x="\varphi = (n-m)\theta_i"/>, multiplying out{" "}
                    <M x="q_{i,1}(k_{i,1}\cos\varphi - k_{i,2}\sin\varphi) + q_{i,2}(k_{i,1}\sin\varphi + k_{i,2}\cos\varphi)"/> and collecting the
                    cosine and sine terms gives the sum on the right.
                </p>} ko={<p>
                    회전은 orthogonal이므로 <M x="m\theta_i"/>만큼 회전하는 행렬의 transpose는 <M x="-m\theta_i"/>만큼의 회전이다. 같은 평면의 회전을 합성하면 각도가
                    더해진다. 따라서 <M x="R_m^{\top} R_n = R_{-m} R_n = R_{n-m}"/>이고{" "}
                    <M x="(R_m q)^{\top} R_n k = q^{\top} R_m^{\top} R_n k = q^{\top} R_{n-m} k"/>이다. 한 쌍에서{" "}
                    <M x="\varphi = (n-m)\theta_i"/>로 두고{" "}
                    <M x="q_{i,1}(k_{i,1}\cos\varphi - k_{i,2}\sin\varphi) + q_{i,2}(k_{i,1}\sin\varphi + k_{i,2}\cos\varphi)"/>를 전개하여 cosine 항과 sine
                    항으로 묶으면 오른쪽의 합을 얻는다.
                </p>}/>
            </Proof>
            <h3>ALiBi</h3>
            <T en={<p>
                ALiBi (Press et al., 2021) leaves queries and keys unchanged and subtracts from the score a penalty proportional to the distance:
            </p>} ko={<p>
                ALiBi(Press et al., 2021)는 query와 key를 바꾸지 않고, 거리에 비례하는 값을 score에서 뺀다.
            </p>}/>
            <Equation x="e_{ij} = \frac{q_i^{\top} k_j}{\sqrt{d_h}} - s_h\, (i - j), \qquad j \le i" terms={[
                ["e_{ij}", t("score of position j for the query of position i", "위치 i의 query에 대한 위치 j의 score")],
                ["q_i, k_j", t("query of position i and key of position j", "위치 i의 query와 위치 j의 key")],
                ["d_h", t("dimension of a head", "head의 차원")],
                ["s_h", t("new term: fixed positive slope of head h; for eight heads 1/2, 1/4, …, 1/256", "새로 추가된 항. head h의 고정된 양의 slope. head가 여덟 개이면 1/2, 1/4, …, 1/256")],
            ]}/>
            <T en={<p>
                After the softmax the penalty multiplies each unnormalized weight by <M x="e^{-s_h (i-j)}"/>. With equal scores and four positions, a slope
                of 1/2 gives the weights 0.102, 0.167, 0.276 and 0.455 in order of position, whereas a slope of 1/256 gives almost uniform weights
                between 0.248 and 0.252. Heads with different slopes thus read contexts of different lengths. Table 1 compares the four methods.
            </p>} ko={<p>
                Softmax를 거치면 이 항은 normalization 이전의 weight에 <M x="e^{-s_h (i-j)}"/>를 곱하는 것과 같다. 네 위치의 score가 같을 때 slope가 1/2이면
                weight는 위치 순서대로 0.102, 0.167, 0.276, 0.455이고, slope가 1/256이면 0.248과 0.252 사이로 거의 균등하다. 즉 slope가 다른 head는 서로 다른 길이의 context를
                참조한다. 표 1은 네 방법을 비교한 것이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Methods for supplying the position", "표 1. 위치 정보를 주는 방법")}</caption>
                <thead><tr><th/><th>{t("applied to", "적용 대상")}</th><th>{t("learned parameters", "학습 파라미터")}</th><th>{t("beyond the training length", "학습 길이를 넘는 위치")}</th><th>{t("position enters the score through", "score에 들어가는 위치 정보")}</th></tr></thead>
                <tbody>
                    <tr><th>Learned</th><td>{t("input", "입력")}</td><td><M x="n_{\max} d"/></td><td>{t("undefined", "정의되지 않음")}</td><td>{t("absolute positions", "절대 위치")}</td></tr>
                    <tr><th>Sinusoidal</th><td>{t("input", "입력")}</td><td>0</td><td>{t("defined", "정의됨")}</td><td>{t("absolute positions", "절대 위치")}</td></tr>
                    <tr><th>RoPE</th><td>{t("queries and keys", "query와 key")}</td><td>0</td><td>{t("defined", "정의됨")}</td><td><M x="n - m"/></td></tr>
                    <tr><th>ALiBi</th><td>score</td><td>0</td><td>{t("defined", "정의됨")}</td><td><M x="i - j"/></td></tr>
                </tbody>
            </table>
            <T en={<p>
                That an encoding is defined for a position does not imply that the model works there. The projections have only been trained on the
                offsets that occurred in training. Press et al. (2021) report that the methods in use at the time did not extrapolate efficiently and
                that ALiBi retains its performance on inputs much longer than those of training. The model of the page <PageLink slug="llm"/> uses RoPE.
            </p>} ko={<p>
                어떤 위치에서 encoding이 정의된다고 해서 모델이 그 위치에서 잘 작동하는 것은 아니다. Projection은 학습에 나온 offset으로만 학습되었기 때문이다. Press et al.(2021)은
                당시의 방법들이 학습보다 긴 입력에 효율적으로 extrapolate하지 못하며, ALiBi는 훨씬 긴 입력에서도 성능을 유지한다고 보고한다. <PageLink slug="llm"/> 페이지의 모델은 RoPE를 쓴다.
            </p>}/>

            <h2>Multi-Head Attention</h2>
            <T en={<p>
                A single head produces one weighted average per position. If a position needs two different items, for example the subject and the
                verb of a sentence, one set of weights can only mix their values. Several heads with separate projections operate in parallel, and
                their outputs are concatenated and projected:
            </p>} ko={<p>
                Head 하나는 위치마다 하나의 가중평균을 만든다. 한 위치에 서로 다른 두 정보, 예를 들어 문장의 주어와 동사가 필요하면, weight 한 벌로는 두 value를 섞을 수밖에
                없다. 서로 다른 projection을 갖는 여러 head를 병렬로 계산하고, 그 출력을 이어 붙인 뒤 다시 projection한다.
            </p>}/>
            <Equation x="\operatorname{MHA}(X) = \big[\, \operatorname{head}_1(X);\; \dots;\; \operatorname{head}_H(X) \,\big]\, W_o, \qquad d_h = d / H" terms={[
                ["\\operatorname{head}_h", t("h-th head, with its own projections; output n × dₕ", "고유한 projection을 갖는 h번째 head. 출력은 n × dₕ")],
                ["H", t("number of heads, 4 on this page", "head의 수. 이 페이지에서는 4")],
                ["W_o", t("output projection, d × d; it combines the heads", "출력 projection. d × d이며 head의 출력을 결합한다")],
                ["d", t("dimension of the model, 96", "모델의 차원. 96")],
                ["d_h", t("dimension of a head", "head의 차원")],
            ]}/>
            <T en={<p>
                Each head has three matrices of size <M x="d \times d_h"/>, so the <M x="H"/> heads contain{" "}
                <M x="3 H d\, d_h = 3 d^2"/> parameters. With <M x="W_o"/> the total is <M x="4 d^2"/>, which does not depend on the number of heads. For{" "}
                <M x="d = 96"/> this is 36,864. In exchange, the scores of a head are inner products in <M x="d/H"/> dimensions, so its score
                matrix <M x="QK^{\top}"/> has rank at most <M x="d/H"/>. An implementation computes the three projections of all heads as single{" "}
                <M x="d \times d"/> products and reshapes the result to <M x="H \times n \times d_h"/>.
            </p>} ko={<p>
                Head마다 <M x="d \times d_h"/> 행렬이 세 개 있으므로 <M x="H"/>개 head의 파라미터는 <M x="3 H d\, d_h = 3 d^2"/>개이다.{" "}
                <M x="W_o"/>를 더하면 <M x="4 d^2"/>이고, 이 값은 head의 수와 무관하다. <M x="d = 96"/>이면 36,864개이다. 그 대신 head 하나의 score
                는 <M x="d/H"/>차원의 내적이므로 score 행렬 <M x="QK^{\top}"/>의 rank는 <M x="d/H"/> 이하이다. 구현에서는 모든 head의 projection을 각각
                하나의 <M x="d \times d"/> 곱으로 계산하고, 결과를 <M x="H \times n \times d_h"/>로 reshape한다.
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
                ["\\operatorname{LN}", t("layer normalization, applied to each position", "위치마다 적용되는 layer normalization")],
                ["\\mu, \\sigma^2", t("mean and variance over the components of z", "z의 성분에 대한 평균과 분산")],
                ["g, b", t("learned gain and bias", "학습되는 gain과 bias")],
                ["\\epsilon", t("small constant, 10⁻⁵", "작은 상수. 10⁻⁵")],
                ["\\odot", t("element-wise product", "element-wise product")],
            ]}/>
            <h3>{t("Feed-forward network", "Feed-forward network")}</h3>
            <T en={<p>
                If the attention weights are held fixed, the output <M x="A V"/> is linear in the values, and a stack of such layers remains linear. The
                feed-forward network supplies a non-linear transformation of each position. It uses the same weights at every position and no
                information from other positions. With a hidden layer of <M x="4d"/> units it has <M x="8 d^2 + 5 d"/> parameters, about two thirds of the
                block.
            </p>} ko={<p>
                Attention weight가 고정되면 출력 <M x="A V"/>는 value에 대해 선형이고, 이런 layer를 여러 개 쌓아도 선형이다. Feed-forward network는 각 위치에 비선형 변환을
                제공한다. 모든 위치에 같은 weight를 쓰며 다른 위치의 정보는 쓰지 않는다. Hidden unit이 <M x="4d"/>개이면 파라미터는{" "}
                <M x="8 d^2 + 5 d"/>개로, block 전체의 약 3분의 2이다.
            </p>}/>

            <h3>{t("Residual connection", "Residual connection")}</h3>
            <T en={<p>
                Each sublayer of the block has the form <M x="x \mapsto x + F(x)"/> (He et al., 2015). Let <M x="x_l"/> be the input of
                sublayer <M x="l"/>, with all positions stacked into one vector. Applying the definition repeatedly gives the first expression below,
                and the chain rule gives the second (He et al., 2016):
            </p>} ko={<p>
                Block의 각 sublayer는 <M x="x \mapsto x + F(x)"/>의 형태이다(He et al., 2015). 모든 위치를 한 벡터로 쌓은 sublayer{" "}
                <M x="l"/>의 입력을 <M x="x_l"/>이라 하자. 정의를 반복해서 대입하면 아래의 첫째 식을 얻고, chain rule을 적용하면 둘째 식을 얻는다(He et al., 2016).
            </p>}/>
            <Equation x="x_L = x_l + \sum_{k=l}^{L-1} F_k(x_k), \qquad \frac{\partial \mathcal{L}}{\partial x_l} = \left( I + \frac{\partial}{\partial x_l} \sum_{k=l}^{L-1} F_k(x_k) \right)^{\!\top} \frac{\partial \mathcal{L}}{\partial x_L}" terms={[
                ["x_l", t("input of sublayer l, all positions stacked", "sublayer l의 입력. 모든 위치를 쌓은 벡터")],
                ["F_k", t("sublayer k including its normalization: attention or feed-forward network", "normalization을 포함한 sublayer k. attention 또는 feed-forward network")],
                ["L", t("number of sublayers, 6 on this page", "sublayer의 수. 이 페이지에서는 6")],
                ["\\mathcal{L}", t("loss", "loss")],
                ["I", t("identity matrix", "identity 행렬")],
            ]}/>
            <T en={<p>
                The gradient at the output reaches every <M x="x_l"/> through the identity, with a coefficient of one. Without the residual connection the
                gradient would be the product of all sublayer Jacobians, which can vanish in the same way as the product over time steps in an RNN.
                The sum on the left also shows that the final representation is the input embedding plus the contributions of all sublayers. The page{" "}
                <PageLink slug="normalization"/> derives the expansion of this product into paths and the combined effect of normalization and residual connections.
            </p>} ko={<p>
                출력의 gradient는 identity를 통해 계수 1로 모든 <M x="x_l"/>에 도달한다. Residual connection이 없으면 gradient는 모든 sublayer Jacobian의
                곱이 되며, RNN에서 time step에 걸친 곱이 그러하듯 사라질 수 있다. 왼쪽 식은 마지막 표현이 입력 embedding과 모든 sublayer 출력의 합이라는 것도 보여 준다. 이 곱을 경로로 전개한 식과,
                normalization과 residual connection을 함께 쓸 때의 효과는 <PageLink slug="normalization"/> 페이지에서 유도한다.
            </p>}/>

            <h3>{t("Layer normalization: post-LN and pre-LN", "Layer normalization: post-LN과 pre-LN")}</h3>
            <T en={<p>
                Layer normalization (Ba et al., 2016) removes the mean of the components of a vector and divides by their standard deviation. Ignoring{" "}
                <M x="\epsilon"/>, <M x="\operatorname{LN}(a z + c \mathbf{1}) = \operatorname{LN}(z)"/> for every <M x="a > 0"/> and every <M x="c"/>, because the mean becomes{" "}
                <M x="a\mu + c"/> and the standard deviation <M x="a\sigma"/>. The input of a sublayer therefore has the same scale regardless of the
                scale of the residual sum. The normalization can be placed in two ways:
            </p>} ko={<p>
                Layer normalization(Ba et al., 2016)은 벡터 성분의 평균을 빼고 표준편차로 나눈다. <M x="\epsilon"/>을 무시하면 모든{" "}
                <M x="a > 0"/>와 <M x="c"/>에 대해 <M x="\operatorname{LN}(a z + c \mathbf{1}) = \operatorname{LN}(z)"/>이다. 평균은 <M x="a\mu + c"/>, 표준편차는{" "}
                <M x="a\sigma"/>가 되기 때문이다. 따라서 residual 합의 크기와 관계없이 sublayer의 입력은 같은 크기를 갖는다. Normalization의 위치에는 두 가지가 있다.
            </p>}/>
            <Equation x="\text{post-LN:}\;\; x_{l+1} = \operatorname{LN}\big( x_l + F_l(x_l) \big), \qquad \text{pre-LN:}\;\; x_{l+1} = x_l + F_l\big( \operatorname{LN}(x_l) \big)" terms={[
                ["x_l", t("input of sublayer l", "sublayer l의 입력")],
                ["F_l", t("attention or feed-forward network, here without normalization", "attention 또는 feed-forward network. 여기서는 normalization을 포함하지 않는다")],
                ["\\operatorname{LN}", t("layer normalization", "layer normalization")],
            ]}/>
            <T en={<p>
                The original transformer used post-LN. There the identity path is interrupted, and the gradient is multiplied by the Jacobian of LN at
                every sublayer. For unit gain this Jacobian is
            </p>} ko={<p>
                최초의 transformer는 post-LN을 썼다. 이 경우 identity 경로가 끊기고, gradient에는 sublayer마다 LN의 Jacobian이 곱해진다. Gain이 1일 때 이
                Jacobian은 다음과 같다.
            </p>}/>
            <Equation x="\frac{\partial \operatorname{LN}(z)}{\partial z} = \frac{1}{\sigma} \left( I - \frac{1}{d} \mathbf{1}\mathbf{1}^{\top} - \frac{1}{d} \hat z \hat z^{\top} \right), \qquad \hat z = \frac{z - \mu \mathbf{1}}{\sigma}" terms={[
                ["\\mu, \\sigma", t("mean and standard deviation over the d components of z", "z의 d개 성분에 대한 평균과 표준편차")],
                ["\\hat z", t("normalized vector", "normalization된 벡터")],
                ["\\mathbf{1}", t("vector of ones", "모든 성분이 1인 벡터")],
            ]}/>
            <T en={<p>
                It follows by the product rule from <M x="\partial \mu / \partial z = \mathbf{1}^{\top}/d"/> and{" "}
                <M x="\partial \sigma / \partial z = \hat z^{\top}/d"/>. The bracket is a projection, so the norm of the gradient is scaled by at
                most <M x="1/\sigma"/>. If <M x="x_l"/> and <M x="F_l(x_l)"/> are uncorrelated and both have unit variance, then{" "}
                <M x="\sigma = \sqrt 2"/>, and the path through six sublayers is scaled by <M x="2^{-3}"/>. In pre-LN the path has no such factor. Xiong et al.
                (2020) analyzed both forms at initialization. In post-LN the expected gradient near the output layer is large, which makes a
                learning-rate warm-up necessary, whereas pre-LN can be trained without it. Since the residual sum of pre-LN grows with depth, a final
                normalization is required before the output layer. The model on this page is pre-LN.
            </p>} ko={<p>
                이 식은 <M x="\partial \mu / \partial z = \mathbf{1}^{\top}/d"/>와 <M x="\partial \sigma / \partial z = \hat z^{\top}/d"/>에 곱의 미분법을 적용하면
                얻는다. 괄호 안은 projection이므로 gradient의 norm은 최대 <M x="1/\sigma"/>배가 된다. <M x="x_l"/>과 <M x="F_l(x_l)"/>이 상관이 없고 분산이 모두
                1이면 <M x="\sigma = \sqrt 2"/>이므로, sublayer 여섯 개를 지나는 경로에는 <M x="2^{-3}"/>이 곱해진다. Pre-LN의 경로에는 이런 계수가 없다. Xiong et
                al.(2020)은 초기화 시점에서 두 형태를 분석했다. Post-LN에서는 출력층 근처의 gradient 기댓값이 커서 learning rate warm-up이 필요하지만, pre-LN은 warm-up
                없이 학습할 수 있다. Pre-LN의 residual 합은 깊이에 따라 커지므로 출력층 앞에 normalization이 한 번 더 필요하다. 이 페이지의 모델은 pre-LN이다.
            </p>}/>

            <Example title={t("parameter count of the model on this page", "이 페이지 모델의 파라미터 수")}>
                <T en={<p>
                    The vocabulary has 34 characters, the context 160 positions, and <M x="d = 96"/>. The embeddings
                    contain <M x="34 \cdot 96 + 160 \cdot 96 = 18{,}624"/> parameters. A block contains{" "}
                    <M x="4 \cdot 96^2 = 36{,}864"/> in attention, <M x="8 \cdot 96^2 + 5 \cdot 96 = 74{,}208"/> in the feed-forward network
                    and <M x="4 \cdot 96 = 384"/> in the two normalizations, together 111,456. The final normalization has 192 and the output
                    layer <M x="34 \cdot 96 + 34 = 3{,}298"/>. The total is{" "}
                    <M x="18{,}624 + 3 \cdot 111{,}456 + 192 + 3{,}298 = 356{,}482"/>.
                </p>} ko={<p>
                    Vocabulary는 글자 34개, context는 160 위치, <M x="d = 96"/>이다. Embedding의 파라미터는{" "}
                    <M x="34 \cdot 96 + 160 \cdot 96 = 18{,}624"/>개이다. Block 하나에는 attention에 <M x="4 \cdot 96^2 = 36{,}864"/>개,
                    feed-forward network에 <M x="8 \cdot 96^2 + 5 \cdot 96 = 74{,}208"/>개, 두 normalization에 <M x="4 \cdot 96 = 384"/>개가 있어 합은 111,456개이다. 마지막
                    normalization은 192개, 출력층은 <M x="34 \cdot 96 + 34 = 3{,}298"/>개이다. 전체는{" "}
                    <M x="18{,}624 + 3 \cdot 111{,}456 + 192 + 3{,}298 = 356{,}482"/>개이다.
                </p>}/>
            </Example>

            <h2>{t("Encoder, Decoder and Decoder-Only Models", "Encoder, decoder, decoder-only 모델")}</h2>
            <T en={<p>
                The original transformer was an encoder-decoder model for translation. The encoder reads the source sentence without a mask, since the
                whole sentence is known. Each decoder block has a masked self-attention sublayer, a cross-attention sublayer, in which the queries come
                from the decoder and the keys and values from the encoder output, and a feed-forward network. Later models use only one of the two
                stacks.
            </p>} ko={<p>
                최초의 transformer는 번역을 위한 encoder-decoder 모델이었다. Encoder는 원문 전체를 알고 있으므로 mask 없이 읽는다. Decoder block은 masked
                self-attention, cross-attention, feed-forward network의 세 sublayer로 이루어진다. Cross-attention의 query는 decoder에서, key와 value는 encoder
                출력에서 나온다. 이후의 모델은 둘 중 한쪽만 쓰기도 한다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Variants of the transformer", "표 2. Transformer의 변형")}</caption>
                <thead><tr><th/><th>mask</th><th>{t("sublayers per block", "block의 sublayer")}</th><th>{t("typical objective", "대표적인 목적 함수")}</th></tr></thead>
                <tbody>
                    <tr><th>Encoder-only</th><td>{t("none", "없음")}</td><td>2</td><td>{t("prediction of masked tokens (Devlin et al., 2018)", "가린 token의 예측(Devlin et al., 2018)")}</td></tr>
                    <tr><th>Decoder-only</th><td>causal</td><td>2</td><td>{t("next-token prediction", "다음 token 예측")}</td></tr>
                    <tr><th>Encoder-decoder</th><td>{t("causal in the decoder", "decoder만 causal")}</td><td>{t("2 and 3", "2, 3")}</td><td>{t("next target token given the source", "원문이 주어졌을 때 번역문의 다음 token 예측")}</td></tr>
                </tbody>
            </table>
            <T en={<p>
                An encoder-only model cannot be trained by next-token prediction, because without a mask the output at position <M x="i"/> may
                read <M x="w_{i+1}"/> directly. The page <PageLink slug="pretraining"/> derives what masked prediction estimates instead and compares it with the causal objective. The image encoder on the VLM page is of this type.
            </p>} ko={<p>
                Encoder-only 모델은 다음 token 예측으로 학습할 수 없다. Mask가 없으면 위치 <M x="i"/>의 출력이 <M x="w_{i+1}"/>을 직접 읽을 수 있기 때문이다. 그 대신 쓰는 masked prediction이 무엇을 추정하는지는 <PageLink slug="pretraining"/> 페이지에서 유도하고 causal 목적함수와 비교한다. VLM
                페이지의 image encoder가 이 유형이다.
            </p>}/>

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

            <h2>{t("Training", "학습")}</h2>
            <T en={<p>
                The loss is the cross-entropy between the predicted distribution and the next token, averaged over all positions. During training the
                true previous tokens are the input at every position, so all positions are computed in one pass. Generation still requires one pass
                per token. The original transformer added two techniques.
            </p>} ko={<p>
                Loss는 예측한 분포와 다음 token 사이의 cross-entropy를 모든 위치에 대해 평균한 것이다. 학습할 때는 모든 위치에서 실제 앞 token을 입력으로 쓰므로 한 번에
                계산할 수 있다. 생성할 때는 여전히 token마다 한 번씩 계산해야 한다. 최초의 transformer는 여기에 두 가지 기법을 더했다.
            </p>}/>
            <Equation x="\eta_s = d^{-1/2} \min\!\left( s^{-1/2},\; s\, s_{\text{w}}^{-3/2} \right), \qquad q_k = (1 - \varepsilon)\, [k = y] + \frac{\varepsilon}{K}" terms={[
                ["\\eta_s", t("learning rate at step s", "step s의 learning rate")],
                ["d", t("dimension of the model", "모델의 차원")],
                ["s_{\\text{w}}", t("new term: number of warm-up steps, 4,000 in the paper", "새로 추가된 항. warm-up step 수. 논문에서는 4,000")],
                ["q_k", t("new term: smoothed target probability of token k", "새로 추가된 항. smoothing을 적용한 token k의 target 확률")],
                ["y", t("correct token", "정답 token")],
                ["\\varepsilon", t("smoothing constant, 0.1 in the paper", "smoothing 상수. 논문에서는 0.1")],
                ["K", t("size of the vocabulary", "vocabulary 크기")],
            ]}/>
            <T en={<ul>
                <li><strong>Learning-rate warm-up.</strong> The rate increases linearly for <M x="s_{\text{w}}"/> steps and then decreases with the
                    inverse square root of the step. The two arguments of the minimum are equal at <M x="s = s_{\text{w}}"/>, where the rate has its
                    maximum <M x="(d\, s_{\text{w}})^{-1/2}"/>. For <M x="d = 512"/> and 4,000 steps this is <M x="7.0 \times 10^{-4}"/>.</li>
                <li><strong>Label smoothing.</strong> The cross-entropy <M x="-\sum_k q_k \log p_k"/> equals the entropy of <M x="q"/> plus{" "}
                    <M x="\operatorname{KL}(q \,\|\, p)"/>, so it is smallest at <M x="p = q"/>. The optimal difference between the score of the correct token
                    and the others is then <M x="\log(1 + K(1-\varepsilon)/\varepsilon)"/>, which is finite. With a one-hot target it would be infinite. For{" "}
                    <M x="K = 34"/> and <M x="\varepsilon = 0.1"/> the difference is 5.73 and the correct token receives at most probability
                    0.903. The ordinary loss of a perfectly fitted token is then <M x="-\log 0.903 = 0.102"/> nats instead of 0, which explains why Vaswani et
                    al. observed a worse perplexity together with better accuracy and BLEU.</li>
            </ul>} ko={<ul>
                <li><strong>Learning rate warm-up.</strong> Learning rate는 <M x="s_{\text{w}}"/> step 동안 선형으로 증가한 뒤 step의 제곱근에 반비례하여
                    감소한다. 최솟값의 두 인자는 <M x="s = s_{\text{w}}"/>에서 같고, 이때 learning rate가 최댓값 <M x="(d\, s_{\text{w}})^{-1/2}"/>을 갖는다.{" "}
                    <M x="d = 512"/>이고 4,000 step이면 <M x="7.0 \times 10^{-4}"/>이다.</li>
                <li><strong>Label smoothing.</strong> Cross-entropy <M x="-\sum_k q_k \log p_k"/>는 <M x="q"/>의 entropy와{" "}
                    <M x="\operatorname{KL}(q \,\|\, p)"/>의 합이므로 <M x="p = q"/>에서 최소가 된다. 이때 정답 token과 나머지 token의 score 차이는{" "}
                    <M x="\log(1 + K(1-\varepsilon)/\varepsilon)"/>로 유한하다. Target이 one-hot이면 이 차이는 무한대이다. <M x="K = 34"/>,{" "}
                    <M x="\varepsilon = 0.1"/>이면 score 차이는 5.73이고 정답 token의 확률은 최대 0.903이다. 이 경우 완전히 맞춘 token에서도 보통의 loss는 0이 아니라{" "}
                    <M x="-\log 0.903 = 0.102"/> nat이다. Vaswani et al.이 관찰한, accuracy와 BLEU는 좋아지지만 perplexity는 나빠지는 현상이 이로써 설명된다.</li>
            </ul>}/>
            <T en={<p>
                The model on this page uses neither technique. It is pre-LN with three blocks and was trained with Adam, a cosine schedule that starts at
                a learning rate of 0.003, and gradient clipping at norm 1.
            </p>} ko={<p>
                이 페이지의 모델은 두 기법을 모두 쓰지 않는다. Block이 세 개인 pre-LN 구조이며, Adam, 0.003에서 시작하는 cosine learning rate schedule, norm 1의 gradient
                clipping으로 학습했다.
            </p>}/>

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
                Both models were trained for 6,000 steps on windows of 160 characters from the same text, with the same batch size, optimizer and
                learning-rate schedule. The transformer has 356,482 parameters and the LSTM 306,722. The held-out loss is 0.821 nats per character
                for the transformer and 0.845 for the LSTM. Table 3 reports the loss on 2,000 held-out characters when the model may read only the
                preceding <M x="k"/> characters.
            </p>} ko={<p>
                두 모델 모두 같은 글에서 추출한 길이 160의 구간으로 6,000 step 학습했으며, batch size, optimizer, learning rate schedule이 같다.
                파라미터 수는 transformer가 356,482개, LSTM이 306,722개이다. 학습에 사용하지 않은 글에서의 loss는 글자당 transformer가 0.821 nat,
                LSTM이 0.845 nat이다. 표 3은 모델의 입력을 직전 <M x="k"/>글자로 제한했을 때, 학습에 사용하지 않은 글자 2,000개에서 측정한 loss이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Loss (nats per character) by length of the available context", "표 3. 사용할 수 있는 context의 길이에 따른 loss(글자당 nat)")}</caption>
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
            <T en={<p>
                Table 4 follows from counting multiplications in one block. The four projections of attention cost <M x="4 n d^2"/>. The scores cost{" "}
                <M x="n^2 d_h"/> per head, <M x="n^2 d"/> in total, and the weighted sums the same amount. The feed-forward network costs{" "}
                <M x="8 n d^2"/>.
            </p>} ko={<p>
                표 4는 block 하나의 곱셈 수를 세어 얻는다. Attention의 projection 네 개에는 <M x="4 n d^2"/>이 든다. Score 계산은 head마다{" "}
                <M x="n^2 d_h"/>, 전체 <M x="n^2 d"/>이고 가중합도 같다. Feed-forward network에는 <M x="8 n d^2"/>이 든다.
            </p>}/>
            <table>
                <caption>{t("Table 4. Cost of one layer for sequence length n and dimension d", "표 4. sequence 길이 n, 차원 d에 대한 layer 하나의 비용")}</caption>
                <thead><tr><th/><th>{t("operations", "연산량")}</th><th>{t("sequential steps", "순차 연산 수")}</th><th>{t("path between two positions", "두 위치 사이의 경로")}</th></tr></thead>
                <tbody>
                    <tr><th>Recurrent</th><td><M x="O(n d^2)"/></td><td><M x="O(n)"/></td><td><M x="O(n)"/></td></tr>
                    <tr><th>Self-attention</th><td><M x="O(n^2 d + n d^2)"/></td><td><M x="O(1)"/></td><td><M x="O(1)"/></td></tr>
                </tbody>
            </table>
            <T en={<p>
                Self-attention can be computed for all positions in parallel, and any two positions are connected directly. In exchange, the number
                of scores grows quadratically with the length of the sequence. The quadratic part <M x="2 n^2 d"/> exceeds the linear part{" "}
                <M x="12 n d^2"/> only when <M x="n > 6d"/>. For the model on this page, with <M x="n = 160"/> and <M x="d = 96"/>, a block requires
                4.9 million multiplications in the quadratic part and 17.7 million in the linear part. The attention weights also occupy{" "}
                <M x="H n^2"/> numbers per block if they are stored for the backward pass.
            </p>} ko={<p>
                Self-attention은 모든 위치를 병렬로 계산할 수 있고, 임의의 두 위치가 직접 연결된다. 그 대신 score의 수는 sequence 길이의 제곱에 비례한다. 제곱에 비례하는
                부분 <M x="2 n^2 d"/>는 <M x="n > 6d"/>일 때에만 선형인 부분 <M x="12 n d^2"/>보다 크다. <M x="n = 160"/>, <M x="d = 96"/>인 이
                페이지의 모델에서 block 하나의 곱셈은 제곱 부분이 490만 번, 선형 부분이 1,770만 번이다. Backward 계산을 위해 attention weight를 저장하면 block마다{" "}
                <M x="H n^2"/>개의 수가 필요하다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                Learned position embeddings are defined only up to the training length, so this model cannot process more than 160
                characters. Attention is quadratic in length. A model with characters as tokens also needs many positions for a short
                text. Large language models modify these components, and the page <PageLink slug="llm"/> discusses the changes. The page{" "}
                <PageLink slug="vision-transformer"/> applies the same blocks to images.
            </p>} ko={<p>
                학습되는 position embedding은 학습에 사용한 길이까지만 정의되므로, 이 모델은 160글자를 넘는 글을 처리할 수 없다. Attention의 계산량은 길이의 제곱에
                비례한다. 또한 글자를 token으로 사용하면 짧은 글에도 많은 위치가 필요하다. Large language model은 이러한 구성 요소를 수정하며, <PageLink slug="llm"/> 페이지에서 그 내용을 다룬다.{" "}
                <PageLink slug="vision-transformer"/> 페이지에서는 같은 block을 이미지에 적용한다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/attention/transformer.py", code: python}, {path: "document/src/engine/transformer.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>A. Vaswani et al., <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, 2017.</li>
                <li>J. Su et al., <a href="https://arxiv.org/abs/2104.09864">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>, 2021.</li>
                <li>O. Press, N. A. Smith, M. Lewis, <a href="https://arxiv.org/abs/2108.12409">Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation</a>, 2021.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, 2015.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1603.05027">Identity Mappings in Deep Residual Networks</a>, 2016.</li>
                <li>J. L. Ba, J. R. Kiros, G. E. Hinton, <a href="https://arxiv.org/abs/1607.06450">Layer Normalization</a>, 2016.</li>
                <li>R. Xiong et al., <a href="https://arxiv.org/abs/2002.04745">On Layer Normalization in the Transformer Architecture</a>, 2020.</li>
                <li>J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, <a href="https://arxiv.org/abs/1810.04805">BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding</a>, 2018.</li>
            </ul>
        </>
    )
}

export default Transformer
