import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import CommandLab from "../views/CommandLab"
import python from "../../../python/ai/attention/seq2seq.py?raw"
import commands from "../../../python/ai/attention/commands.py?raw"
import typescript from "../engine/seq2seq.ts?raw"

const Attention = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Attention computes an output as a weighted sum over a set of vectors, where the weights depend on the current query. It was
                introduced for neural machine translation to remove the fixed-length vector between encoder and decoder (Bahdanau et al.,
                2014). This page formulates additive and scaled dot-product attention, derives the gradient through the softmax and the scaling factor from it,
                proves how attention behaves under permutations, examines the alignment learned by a small sequence-to-sequence
                model, and measures its effect on accuracy as the input grows longer.
            </p>} ko={<p>
                Attention은 벡터의 집합에 대한 가중합으로 출력을 계산하며, 이때 weight는 현재의 query에 따라 정해진다. 기계 번역에서 encoder와 decoder 사이의
                fixed-length vector를 없애기 위해 도입되었다(Bahdanau et al., 2014). 이 페이지에서는 additive attention과 scaled
                dot-product attention을 정식화하고, softmax를 통과하는 gradient를 유도하여 scaling factor가 필요한 이유를 설명하며, permutation에 대한
                성질을 증명한다. 이어서 작은 sequence-to-sequence 모델이 학습한 alignment를 분석하고, 입력이 길어질 때 정확도에 미치는 영향을
                측정한다.
            </p>}/>

            <h2>{t("The Fixed-Length Bottleneck", "Fixed-length vector의 bottleneck")}</h2>
            <T en={<p>
                The language models of the previous pages emit one symbol per input symbol. In translation, the output has its own length and order.
                A sequence-to-sequence model consists of an encoder that reads the input <M x="x_1, \dots, x_n"/> and a decoder that generates the
                output <M x="y_1, \dots, y_m"/> until it produces an end symbol. Without attention, the decoder receives only the final encoder state (Sutskever et al., 2014):
            </p>} ko={<p>
                이전 페이지의 language model은 입력 symbol마다 출력 symbol 하나를 낸다. 번역에서는 출력의 길이와 순서가 입력과 다르다.
                Sequence-to-sequence 모델은 입력 <M x="x_1, \dots, x_n"/>을 읽는 encoder와, 종료 symbol이 나올 때까지 출력{" "}
                <M x="y_1, \dots, y_m"/>을 생성하는 decoder로 이루어진다. Attention이 없으면 decoder는 encoder의 마지막 상태만 전달받는다(Sutskever et al., 2014).
            </p>}/>
            <Equation x="h_j = \operatorname{LSTM}(h_{j-1}, x_j), \qquad s_0 = h_n, \qquad s_t = \operatorname{LSTM}(s_{t-1}, y_{t-1})" terms={[
                ["x_j", t("j-th input word", "j번째 입력 단어")],
                ["h_j", t("hidden state of the encoder after word j. The LSTM also passes on its cell state, which is omitted from the notation", "단어 j까지 읽은 encoder의 hidden state. LSTM은 cell state도 함께 전달하며, 표기에서는 생략한다")],
                ["n", t("number of input words", "입력 단어의 수")],
                ["s_t", t("hidden state of the decoder at output step t. The first cell state of the decoder is the last one of the encoder", "출력 step t에서 decoder의 hidden state. decoder의 첫 cell state는 encoder의 마지막 cell state이다")],
                ["y_{t-1}", t("previously generated symbol", "직전에 생성한 symbol")],
            ]}/>
            <T en={<p>
                The dimension of <M x="h_n"/> does not depend on <M x="n"/>, so all information about the input must be stored in a vector of
                constant size. The number of possible inputs grows exponentially with <M x="n"/>, whereas the set of states that can be distinguished
                at finite precision does not grow. Accuracy is therefore expected to decrease for long inputs, as Bahdanau et al. (2014) observed for translation.
                The path from an early word to the output also passes through all intermediate states, with the consequences for the gradient derived on the
                previous pages.
            </p>} ko={<p>
                <M x="h_n"/>의 차원은 <M x="n"/>과 무관하므로 입력에 관한 모든 정보를 일정한 크기의 벡터에 저장해야 한다. 가능한 입력의 수는{" "}
                <M x="n"/>에 대해 지수적으로 증가하지만, 유한한 정밀도에서 구별할 수 있는 상태의 수는 증가하지 않는다. 따라서 긴 입력에서는 정확도가
                감소할 것으로 예상되며, Bahdanau et al.(2014)은 번역에서 이 현상을 관찰했다. 또한 앞쪽 단어에서 출력까지의 경로가 중간의 모든 상태를
                지나므로, 이전 페이지에서 유도한 gradient의 문제가 그대로 나타난다.
            </p>}/>

            <h2>{t("Score Functions", "Score function")}</h2>
            <T en={<p>
                Attention retains all encoder states and computes, at every output step, a separate summary of them. A scalar score measures how relevant each
                state is for the current step, a softmax converts the scores into non-negative weights with sum 1, and the summary is the
                weighted sum. The methods differ in the score. Bahdanau et al. (2014) use a feed-forward network with one hidden layer, which is called
                additive attention. Luong et al. (2015) use a bilinear form or a plain inner product, which are called multiplicative attention:
            </p>} ko={<p>
                Attention은 모든 encoder state를 유지하고, 출력 step마다 이를 새로 요약한다. 스칼라 score가 현재 step에 대한 각 상태의 관련성을
                나타내고, softmax가 score를 0 이상이며 합이 1인 weight로 바꾸며, weighted sum이 요약이 된다. 방법에 따라 score가 다르다.
                Bahdanau et al.(2014)은 hidden layer가 하나인 feed-forward network를 사용하며, 이를 additive attention이라고 한다. Luong et
                al.(2015)은 bilinear form이나 내적을 사용하며, 이를 multiplicative attention이라고 한다.
            </p>}/>
            <Equation x="\text{additive:} \;\; e = w^{\top} \tanh(W_a s + U_a h), \qquad \text{multiplicative:} \;\; e = s^{\top} W_a h \;\;\text{or}\;\; e = s^{\top} h" terms={[
                ["e", t("new term: score of an encoder state for the current output step", "새로 추가된 항. 현재 출력 step에 대한 encoder state의 score")],
                ["s", t("decoder state", "decoder state")],
                ["h", t("encoder state", "encoder state")],
                ["w, W_a, U_a", t("learned parameters of the score function", "score function의 학습 파라미터")],
            ]}/>
            <T en={<p>
                The inner product requires that both states have the same dimension and are comparable component by component. The matrix{" "}
                <M x="W_a"/> removes this requirement. The additive form is not restricted to a bilinear relation, but it evaluates a tanh for
                every pair of states. Multiplicative scores of all pairs are entries of one matrix product. Vaswani et al. (2017) state that the two forms have
                similar theoretical complexity and that the inner product is much faster and more space-efficient in practice. Bahdanau
                et al. compute the score from the previous decoder state <M x="s_{t-1}"/>, and Luong et al. from the current one. This page uses <M x="s_{t-1}"/>.
            </p>} ko={<p>
                내적을 사용하려면 두 상태의 차원이 같고 성분별로 비교할 수 있어야 한다. 행렬 <M x="W_a"/>를 사용하면 이 조건이 필요 없다. Additive
                형태는 bilinear 관계에 제한되지 않지만 상태의 쌍마다 tanh를 계산해야 한다. Multiplicative score는 모든 쌍의 값이 행렬곱 하나의
                원소가 된다. Vaswani et al.(2017)에 따르면 두 형태의 이론적인 계산량은 비슷하지만, 실제로는 내적이 훨씬 빠르고 메모리도 적게 사용한다.
                Bahdanau et al.은 이전 decoder state <M x="s_{t-1}"/>에서, Luong et al.은 현재 decoder state에서 score를 계산한다. 이 페이지에서는{" "}
                <M x="s_{t-1}"/>을 사용한다.
            </p>}/>

            <h2>Scaled Dot-Product Attention</h2>
            <T en={<p>
                In the form of Vaswani et al. (2017), the previous decoder state is mapped to a query, and each encoder state
                is mapped to a key and a value. The separation allows a state to be compared by one representation and to pass on another. The score is the inner product of query and key, divided by the square
                root of their dimension:
            </p>} ko={<p>
                Vaswani et al.(2017)의 형태에서는 이전 decoder state를 query로, 각 encoder state를 key와 value로 변환한다. Key와 value를
                구분하면 비교에 사용하는 표현과 전달하는 내용을 다르게 할 수 있다. Score는 query와 key의 내적을 차원의 제곱근으로 나눈 값이다.
            </p>}/>
            <Equation x="\begin{aligned} q_t &= W_q\, s_{t-1}, \quad k_j = W_k\, h_j, \quad v_j = W_v\, h_j \\ e_{t,j} &= \frac{q_t^{\top} k_j}{\sqrt{d}} \\ \alpha_{t,j} &= \frac{\exp e_{t,j}}{\sum_{i=1}^{n} \exp e_{t,i}} \\ c_t &= \sum_{j=1}^{n} \alpha_{t,j}\, v_j \end{aligned}" terms={[
                ["s_{t-1}", t("previous decoder state", "이전 decoder state")],
                ["h_j", t("encoder state after word j", "단어 j까지 읽은 encoder state")],
                ["q_t", t("new term: query, a representation of what the decoder requires", "새로 추가된 항. query. decoder가 필요로 하는 정보의 표현")],
                ["k_j", t("new term: key, compared with the query", "새로 추가된 항. key. query와 비교되는 벡터")],
                ["v_j", t("new term: value, the content that is passed on", "새로 추가된 항. value. 실제로 전달되는 내용")],
                ["W_q, W_k, W_v", t("learned projection matrices", "학습되는 projection 행렬")],
                ["d", t("dimension of queries and keys, 64 on this page", "query와 key의 차원. 이 페이지에서는 64")],
                ["e_{t,j}", t("score of word j at step t", "step t에서 단어 j의 score")],
                ["\\alpha_{t,j}", t("attention weight; non-negative and summing to 1 over j", "attention weight. 0 이상이며 j에 대한 합이 1이다")],
                ["c_t", t("context vector", "context 벡터")],
            ]}/>
            <T en={<p>
                The context vector is an additional input to the decoder: <M x="s_t = \operatorname{LSTM}(s_{t-1}, [y_{t-1}; c_t])"/>. Every
                encoder state is connected to every decoder step by a path of constant length, which also shortens the path of the gradient.
            </p>} ko={<p>
                Context 벡터는 decoder의 추가 입력이 된다. 즉 <M x="s_t = \operatorname{LSTM}(s_{t-1}, [y_{t-1}; c_t])"/>이다. 모든
                encoder state가 모든 decoder step과 일정한 길이의 경로로 연결되므로 gradient가 지나는 경로도 짧아진다.
            </p>}/>

            <T en={<p>
                Since the weights are non-negative and sum to 1, <M x="c_t"/> lies in the convex hull of the values. If all scores are equal, it is
                their mean. If one score exceeds all others by a large margin, it approaches the corresponding value. For several queries, stored as
                the rows of <M x="Q"/>, and keys and values stored as the rows of <M x="K"/> and <M x="V"/>, all outputs are the rows of one matrix, with the softmax applied to each row:
            </p>} ko={<p>
                Weight는 0 이상이고 합이 1이므로 <M x="c_t"/>는 value들의 convex hull에 속한다. 모든 score가 같으면 value의 평균이고, 한 score가
                나머지보다 훨씬 크면 해당 value에 가까워진다. 여러 query를 <M x="Q"/>의 행으로, key와 value를 <M x="K"/>와 <M x="V"/>의 행으로
                두면 모든 출력은 한 행렬의 행이 된다. Softmax는 행마다 적용한다.
            </p>}/>
            <Equation x="\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left( \frac{Q K^{\top}}{\sqrt{d}} \right) V" terms={[
                ["Q", t("queries, one row per output position", "query. 출력 위치마다 한 행")],
                ["K, V", t("keys and values, one row per input position", "key와 value. 입력 위치마다 한 행")],
                ["d", t("dimension of queries and keys", "query와 key의 차원")],
            ]}/>
            <Example title={t("one query and three words", "query 하나와 단어 세 개")}>
                <T en={<p>
                    Let <M x="d = 4"/>, <M x="q = (1, 0, 1, 0)"/>, and let the keys and values be given by the table. The scores are{" "}
                    <M x="q^{\top} k_j / \sqrt{4}"/>, and the sum of the exponentials is <M x="7.3891 + 2.7183 + 1 = 11.1073"/>. All values are computed without intermediate rounding and shown to four decimals.
                </p>} ko={<p>
                    <M x="d = 4"/>, <M x="q = (1, 0, 1, 0)"/>이고 key와 value는 표와 같다. Score는 <M x="q^{\top} k_j / \sqrt{4}"/>이고, 지수의
                    합은 <M x="7.3891 + 2.7183 + 1 = 11.1073"/>이다. 모든 값은 중간에 반올림하지 않고 계산하여 소수점 아래 네 자리로 표시했다.
                </p>}/>
                <table>
                    <thead><tr><th><M x="j"/></th><th><M x="k_j"/></th><th><M x="v_j"/></th><th><M x="q^{\top} k_j"/></th><th><M x="e_j"/></th><th><M x="\exp e_j"/></th><th><M x="\alpha_j"/></th></tr></thead>
                    <tbody>
                        <tr><td>1</td><td>(2, 0, 2, 0)</td><td>(1, 0)</td><td>4</td><td>2</td><td>7.3891</td><td>0.6652</td></tr>
                        <tr><td>2</td><td>(0, 1, 2, 1)</td><td>(0, 1)</td><td>2</td><td>1</td><td>2.7183</td><td>0.2447</td></tr>
                        <tr><td>3</td><td>(0, 1, 0, 1)</td><td>(1, 1)</td><td>0</td><td>0</td><td>1.0000</td><td>0.0900</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    The context vector is{" "}
                    <M x="c = 0.6652\,(1, 0) + 0.2447\,(0, 1) + 0.0900\,(1, 1) = (0.7553, 0.3348)"/>. The third word contributes although
                    its key is orthogonal to the query, since the softmax assigns a positive weight to every finite score.
                </p>} ko={<p>
                    Context 벡터는{" "}
                    <M x="c = 0.6652\,(1, 0) + 0.2447\,(0, 1) + 0.0900\,(1, 1) = (0.7553, 0.3348)"/>이다. 세 번째 단어의 key는 query와
                    직교하지만 이 단어도 결과에 기여한다. Softmax가 모든 유한한 score에 양의 weight를 부여하기 때문이다.
                </p>}/>
            </Example>

            <h2>{t("Gradient Through the Softmax", "Softmax를 통과하는 gradient")}</h2>
            <T en={<p>
                The weights are differentiable functions of the scores, so the projections are trained together with the rest of the model by
                backpropagation, without supervision of the weights. The gradient also explains the scaling factor.
            </p>} ko={<p>
                Weight는 score에 대해 미분 가능한 함수이다. 따라서 weight에 대한 supervision 없이 backpropagation으로 projection 행렬을 모델의
                나머지 부분과 함께 학습할 수 있다. Scaling factor가 필요한 이유도 이 gradient에서 알 수 있다.
            </p>}/>
            <Theorem title={t("derivatives of the attention output", "attention 출력의 미분")}>
                <T en={<p>
                    For <M x="\alpha = \operatorname{softmax}(e)"/>, <M x="c = \sum_j \alpha_j v_j"/> and a loss <M x="L"/> with gradient{" "}
                    <M x="\bar c = \partial L / \partial c"/>,
                </p>} ko={<p>
                    <M x="\alpha = \operatorname{softmax}(e)"/>, <M x="c = \sum_j \alpha_j v_j"/>이고 loss <M x="L"/>의 gradient가{" "}
                    <M x="\bar c = \partial L / \partial c"/>일 때 다음이 성립한다.
                </p>}/>
                <Equation x="\begin{gathered} \frac{\partial \alpha_i}{\partial e_j} = \alpha_i \big(\mathbb{1}[i = j] - \alpha_j\big), \qquad \frac{\partial L}{\partial e_j} = \alpha_j\, (v_j - c)^{\top} \bar c \\ \frac{\partial L}{\partial v_j} = \alpha_j\, \bar c, \qquad \frac{\partial L}{\partial q} = \frac{1}{\sqrt{d}} \sum_{j} \frac{\partial L}{\partial e_j}\, k_j \end{gathered}" terms={[
                    ["\\alpha_j", t("attention weight of word j", "단어 j의 attention weight")],
                    ["e_j", t("score of word j", "단어 j의 score")],
                    ["v_j, k_j", t("value and key of word j", "단어 j의 value와 key")],
                    ["q", t("query", "query")],
                    ["c", t("context vector", "context 벡터")],
                    ["\\bar c", t("new term: gradient of the loss with respect to the context vector", "새로 추가된 항. context 벡터에 대한 loss의 gradient")],
                    ["\\mathbb{1}[i = j]", t("indicator, 1 if i = j and 0 otherwise", "indicator function. i = j이면 1, 그렇지 않으면 0")],
                    ["d", t("dimension of queries and keys", "query와 key의 차원")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>Let <M x="S = \sum_m \exp e_m"/>, so that <M x="\log \alpha_i = e_i - \log S"/>. Differentiation gives{" "}
                        <M x="\partial \log \alpha_i / \partial e_j = \mathbb{1}[i = j] - \exp(e_j)/S = \mathbb{1}[i = j] - \alpha_j"/>. Multiplication by{" "}
                        <M x="\alpha_i"/> yields the first formula.</li>
                    <li>Therefore <M x="\partial c / \partial e_j = \sum_i \alpha_i (\mathbb{1}[i = j] - \alpha_j)\, v_i = \alpha_j v_j - \alpha_j \sum_i \alpha_i v_i = \alpha_j (v_j - c)"/>.
                        The inner product with <M x="\bar c"/> gives the second formula.</li>
                    <li>The third formula follows from <M x="\partial c / \partial v_j = \alpha_j I"/>, and the last one from{" "}
                        <M x="\partial e_j / \partial q = k_j / \sqrt{d}"/> and the chain rule.</li>
                </ol>} ko={<ol>
                    <li><M x="S = \sum_m \exp e_m"/>이라 하면 <M x="\log \alpha_i = e_i - \log S"/>이다. 이를 미분하면{" "}
                        <M x="\partial \log \alpha_i / \partial e_j = \mathbb{1}[i = j] - \exp(e_j)/S = \mathbb{1}[i = j] - \alpha_j"/>이고,{" "}
                        <M x="\alpha_i"/>를 곱하면 첫 번째 식이 된다.</li>
                    <li>따라서 <M x="\partial c / \partial e_j = \sum_i \alpha_i (\mathbb{1}[i = j] - \alpha_j)\, v_i = \alpha_j v_j - \alpha_j \sum_i \alpha_i v_i = \alpha_j (v_j - c)"/>이다.{" "}
                        <M x="\bar c"/>와 내적하면 두 번째 식을 얻는다.</li>
                    <li>세 번째 식은 <M x="\partial c / \partial v_j = \alpha_j I"/>에서, 마지막 식은{" "}
                        <M x="\partial e_j / \partial q = k_j / \sqrt{d}"/>와 chain rule에서 나온다.</li>
                </ol>}/>
            </Proof>
            <T en={<p>
                A gradient descent step increases the score of word <M x="j"/> if replacing the current context by <M x="v_j"/> would decrease the
                loss to first order, that is, if <M x="(v_j - c)^{\top} \bar c < 0"/>. The components sum to 0, so attention gained by one word is lost by others. The factor{" "}
                <M x="\alpha_j"/> implies that a word with a weight near 0 receives almost no gradient. In the example, with{" "}
                <M x="\bar c = (1, 0)"/>, the gradient of the scores is <M x="(0.1628, -0.1848, 0.0220)"/>. The second word is the only one whose value has a
                first component below 0.7553, and it is the only one whose score increases.
            </p>} ko={<p>
                일차 근사에서 현재 context를 <M x="v_j"/>로 바꾸었을 때 loss가 감소하면, 즉 <M x="(v_j - c)^{\top} \bar c < 0"/>이면 gradient
                descent step은 단어 <M x="j"/>의 score를 증가시킨다. 성분의 합이 0이므로 한 단어의 weight가 늘면 다른 단어의 weight가 줄어든다. 인자{" "}
                <M x="\alpha_j"/>가 있으므로 weight가 0에 가까운 단어는 gradient를 거의 받지 못한다. 위 예제에서 <M x="\bar c = (1, 0)"/>이면
                score의 gradient는 <M x="(0.1628, -0.1848, 0.0220)"/>이다. Value의 첫 성분이 0.7553보다 작은 것은 두 번째 단어뿐이며, score가
                증가하는 것도 이 단어뿐이다.
            </p>}/>

            <h2>{t("The Scaling Factor", "Scaling factor의 역할")}</h2>
            <T en={<p>
                Suppose that the components of <M x="q"/> and <M x="k"/> are independent with mean 0 and variance 1. Then each product
                has mean <M x="\mathbb{E}[q_i]\,\mathbb{E}[k_i] = 0"/> and variance <M x="\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1"/>. The products are
                independent, so their variances add up:
            </p>} ko={<p>
                <M x="q"/>와 <M x="k"/>의 성분이 서로 독립이고 평균이 0, 분산이 1이라고 가정하자. 그러면 각 곱의 평균은{" "}
                <M x="\mathbb{E}[q_i]\,\mathbb{E}[k_i] = 0"/>, 분산은 <M x="\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1"/>이다. 곱들이 서로
                독립이므로 분산을 더할 수 있다.
            </p>}/>
            <Equation x="\operatorname{Var}\!\left( q^{\top} k \right) = \sum_{i=1}^{d} \operatorname{Var}(q_i k_i) = d \quad \Longrightarrow \quad \operatorname{Var}\!\left( \frac{q^{\top} k}{\sqrt{d}} \right) = 1" terms={[
                ["q, k", t("query and key", "query와 key")],
                ["q_i, k_i", t("their i-th components", "각각의 i번째 성분")],
                ["d", t("dimension of the two vectors", "두 벡터의 차원")],
            ]}/>
            <T en={<p>
                Without scaling, the typical magnitude of the scores is <M x="\sqrt{d}"/>, which is 8 for the model on this page. The softmax then approaches a one-hot vector, where its
                gradient is close to zero (Vaswani et al., 2017). The theorem makes this quantitative. Let{" "}
                <M x="J = \operatorname{diag}(\alpha) - \alpha\alpha^{\top}"/> be the Jacobian of the softmax. For every vector <M x="v"/>,{" "}
                <M x="v^{\top} J v = \sum_j \alpha_j v_j^2 - (\sum_j \alpha_j v_j)^2 \ge 0"/>, since this is the variance of <M x="v_j"/> under the
                distribution <M x="\alpha"/>. The norm of a symmetric positive semidefinite matrix is at most its trace, so
            </p>} ko={<p>
                Scaling이 없으면 score의 크기는 대체로 <M x="\sqrt{d}"/>이며, 이 페이지의 모델에서는 8이다. 그러면 softmax의 출력이 one-hot 벡터에
                가까워지고, 이 영역에서 softmax의 gradient는 0에 가깝다(Vaswani et al., 2017). 앞의 정리로 이를 정량적으로 나타낼 수 있다.{" "}
                <M x="J = \operatorname{diag}(\alpha) - \alpha\alpha^{\top}"/>를 softmax의 Jacobian이라 하자. 모든 벡터 <M x="v"/>에 대해{" "}
                <M x="v^{\top} J v = \sum_j \alpha_j v_j^2 - (\sum_j \alpha_j v_j)^2 \ge 0"/>이다. 이 값은 분포 <M x="\alpha"/>에 대한{" "}
                <M x="v_j"/>의 분산이기 때문이다. 대칭이고 positive semidefinite인 행렬의 norm은 trace 이하이므로 다음을 얻는다.
            </p>}/>
            <Equation x="\lVert J \rVert \le \operatorname{tr} J = 1 - \sum_j \alpha_j^2 \le 1 - \alpha_{\max}^2 \le 2\,(1 - \alpha_{\max})" terms={[
                ["J", <T en={<>Jacobian of the softmax, with entries ∂α<sub>i</sub>/∂e<sub>j</sub></>} ko={<>softmax의 Jacobian. 원소는 ∂α<sub>i</sub>/∂e<sub>j</sub></>}/>],
                ["\\alpha_j", t("attention weight of word j", "단어 j의 attention weight")],
                ["\\alpha_{\\max}", t("largest attention weight", "가장 큰 attention weight")],
                ["\\lVert J \\rVert", t("spectral norm", "spectral norm")],
                ["\\operatorname{tr}", t("trace, the sum of the diagonal entries", "trace. 대각 원소의 합")],
            ]}/>
            <T en={<p>
                For the scores <M x="(1, 0, -1)"/> the weights are <M x="(0.665, 0.245, 0.090)"/> and the trace is 0.489. Multiplied by 8, the scores give the
                weights <M x="(0.9997, 0.0003, 10^{-7})"/> and a trace of 0.0007. The gradient of the scores is then smaller by a factor of about 700,
                regardless of whether the selected word is the correct one. The derivation assumes independent components, which holds
                approximately at initialization. During training the projections can increase the scores again, and the model can still produce concentrated weights
                where they reduce the loss.
            </p>} ko={<p>
                Score가 <M x="(1, 0, -1)"/>이면 weight는 <M x="(0.665, 0.245, 0.090)"/>이고 trace는 0.489이다. Score에 8을 곱하면 weight는{" "}
                <M x="(0.9997, 0.0003, 10^{-7})"/>, trace는 0.0007이 된다. 이때 score의 gradient는 약 700분의 1로 작아지며, 선택된 단어가 올바른지와는
                무관하다. 이 유도는 성분이 독립이라고 가정하며, 이 가정은 initialization 직후에 근사적으로 성립한다. 학습이 진행되면 projection 행렬이
                score를 다시 키울 수 있으므로, loss를 줄이는 데 필요한 경우 모델은 한 단어에 집중된 weight를 만들 수 있다.
            </p>}/>

            <h2>Masking</h2>
            <T en={<p>
                In a batch, shorter commands are padded to the length of the longest one, and the padding must not be read. A mask adds{" "}
                <M x="-\infty"/> to the scores of excluded positions before the softmax:
            </p>} ko={<p>
                Batch에서는 짧은 명령의 뒤를 채워 가장 긴 명령과 길이를 맞춘다. 채운 위치는 읽지 않아야 한다. Mask는 softmax를 적용하기 전에 제외할
                위치의 score에 <M x="-\infty"/>를 더한다.
            </p>}/>
            <Equation x="\begin{gathered} \alpha_j = \frac{\exp(e_j + M_j)}{\sum_i \exp(e_i + M_i)}, \qquad M_j = \begin{cases} 0 & j \in \mathcal{A} \\ -\infty & j \notin \mathcal{A} \end{cases} \\ \Longrightarrow \quad \alpha_j = \begin{cases} \exp e_j \,/ \sum_{i \in \mathcal{A}} \exp e_i & j \in \mathcal{A} \\ 0 & j \notin \mathcal{A} \end{cases} \end{gathered}" terms={[
                ["M_j", t("new term: mask of position j", "새로 추가된 항. 위치 j의 mask")],
                ["\\mathcal{A}", t("set of positions that may be read", "읽을 수 있는 위치의 집합")],
                ["e_j", t("score of position j", "위치 j의 score")],
                ["\\alpha_j", t("attention weight of position j", "위치 j의 attention weight")],
            ]}/>
            <T en={<p>
                The result is the softmax over the allowed positions. If the third word of the example is masked, the weights are{" "}
                <M x="(0.7311, 0.2689, 0)"/> and <M x="c = (0.7311, 0.2689)"/>. Setting <M x="\alpha_3"/> to 0 after the softmax instead
                would leave a sum of 0.9100, and the masked word would still influence the other weights through the denominator. If all positions are masked, the expression is{" "}
                <M x="0/0"/>, so an implementation must exclude this case. The transformer uses the same operation to hide later positions.
            </p>} ko={<p>
                결과는 허용된 위치에 대한 softmax이다. 예제에서 세 번째 단어를 mask하면 weight는 <M x="(0.7311, 0.2689, 0)"/>이고{" "}
                <M x="c = (0.7311, 0.2689)"/>이다. Softmax를 적용한 뒤에 <M x="\alpha_3"/>만 0으로 두면 합이 0.9100이 되고, mask한 단어가
                분모를 통해 다른 weight에 계속 영향을 준다. 모든 위치를 mask하면 식이 <M x="0/0"/>이 되므로 구현에서 이 경우를 배제해야 한다.
                Transformer는 같은 연산으로 이후의 위치를 가린다.
            </p>}/>

            <h2>{t("Permutation Invariance and Equivariance", "Permutation invariance와 equivariance")}</h2>
            <T en={<p>
                When queries and keys come from different sequences, as on this page, the operation is called cross-attention. In self-attention, queries, keys
                and values are computed from the same sequence, <M x="Q = XW_q"/>, <M x="K = XW_k"/>, <M x="V = XW_v"/>. The following
                property determines where information about the order of the words must come from.
            </p>} ko={<p>
                이 페이지처럼 query와 key가 서로 다른 sequence에서 나오면 cross-attention이라 한다. Self-attention에서는 query, key, value를 같은
                sequence에서 계산한다. 즉 <M x="Q = XW_q"/>, <M x="K = XW_k"/>, <M x="V = XW_v"/>이다. 다음 성질은 단어의 순서에 관한 정보를
                어디에서 얻어야 하는지를 결정한다.
            </p>}/>
            <Theorem title={t("attention under permutations", "permutation에 대한 attention의 성질")}>
                <T en={<p>
                    Let <M x="P"/> be a permutation matrix. Then <M x="\operatorname{Attention}(Q, PK, PV) = \operatorname{Attention}(Q, K, V)"/>, and
                    the self-attention <M x="\operatorname{SA}(X) = \operatorname{Attention}(XW_q, XW_k, XW_v)"/> satisfies{" "}
                    <M x="\operatorname{SA}(PX) = P \operatorname{SA}(X)"/>.
                </p>} ko={<p>
                    <M x="P"/>를 permutation 행렬이라 하자. 그러면{" "}
                    <M x="\operatorname{Attention}(Q, PK, PV) = \operatorname{Attention}(Q, K, V)"/>이고, self-attention{" "}
                    <M x="\operatorname{SA}(X) = \operatorname{Attention}(XW_q, XW_k, XW_v)"/>는{" "}
                    <M x="\operatorname{SA}(PX) = P \operatorname{SA}(X)"/>를 만족한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Write <M x="\rho"/> for the softmax of each row. Exchanging the columns of a matrix exchanges the entries within each row, and
                    the denominator is a sum over the row, so <M x="\rho(AP^{\top}) = \rho(A)P^{\top}"/>. Exchanging the rows gives{" "}
                    <M x="\rho(PA) = P\rho(A)"/>. With <M x="A = QK^{\top}/\sqrt{d}"/>, the first claim is{" "}
                    <M x="\rho(AP^{\top})\,PV = \rho(A)P^{\top}PV = \rho(A)V"/>, because <M x="P^{\top}P = I"/>. For self-attention the scores become{" "}
                    <M x="PAP^{\top}"/>, and <M x="\rho(PAP^{\top})\,PV = P\rho(A)P^{\top}PV = P\rho(A)V"/>.
                </p>} ko={<p>
                    각 행에 적용하는 softmax를 <M x="\rho"/>라 하자. 행렬의 열을 바꾸면 각 행 안에서 원소의 위치만 바뀌고 분모는 행 전체의 합이므로{" "}
                    <M x="\rho(AP^{\top}) = \rho(A)P^{\top}"/>이다. 행을 바꾸면 <M x="\rho(PA) = P\rho(A)"/>이다.{" "}
                    <M x="A = QK^{\top}/\sqrt{d}"/>라 하면 <M x="P^{\top}P = I"/>이므로{" "}
                    <M x="\rho(AP^{\top})\,PV = \rho(A)P^{\top}PV = \rho(A)V"/>가 되어 첫 번째 주장이 성립한다. Self-attention에서는 score가{" "}
                    <M x="PAP^{\top}"/>이 되고 <M x="\rho(PAP^{\top})\,PV = P\rho(A)P^{\top}PV = P\rho(A)V"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The first property is called permutation invariance and the second permutation equivariance (Lee et al., 2019). Attention thus reads its input
                as a set. In the model on this page the order is not lost, because each encoder state <M x="h_j"/> already depends on the order of
                the words up to <M x="j"/>. A model that replaces the recurrent encoder by self-attention has to add the positions explicitly.
            </p>} ko={<p>
                첫 번째 성질을 permutation invariance, 두 번째 성질을 permutation equivariance라고 한다(Lee et al., 2019). 즉 attention은 입력을
                집합으로 읽는다. 이 페이지의 모델에서는 각 encoder state <M x="h_j"/>가 <M x="j"/>까지의 단어 순서에 이미 의존하므로 순서 정보가
                없어지지 않는다. Recurrent encoder를 self-attention으로 대체한 모델은 위치 정보를 따로 더해야 한다.
            </p>}/>

            <h2>{t("Task", "Task")}</h2>
            <T en={<p>
                The model translates a robot command into a sequence of actions, a reduced form of the SCAN task (Lake &amp; Baroni, 2017). The
                words walk, back, left and right correspond to the actions F, B, L and R. The words twice and thrice repeat the preceding action.
                The conjunction <em>then</em> appends the following clause, and <em>after</em> places the following clause in front of all actions
                obtained so far. For example, “walk twice after left” yields L F F. Because of <em>after</em>, the order of the output differs
                from the order of the input.
            </p>} ko={<p>
                모델은 로봇 명령을 action sequence로 번역한다. SCAN task(Lake &amp; Baroni, 2017)를 축소한 형태이다. 단어 walk, back, left,
                right는 각각 action F, B, L, R에 해당하고, twice와 thrice는 앞의 action을 반복한다. 접속사 then은 뒤의 절을 끝에 덧붙이고, after는 뒤의
                절을 지금까지 얻은 모든 action의 앞에 놓는다. 예를 들어 “walk twice after left”의 답은 L F F이다. After가 있으면 출력의 순서가 입력의 순서와 달라진다.
            </p>}/>

            <Algorithm code={`def translate(x₁, …, xₙ):
    h₁, …, hₙ ← encoder LSTM over the words        # 1
    K, V ← W_k h, W_v h
    s ← hₙ;   y ← <end>
    repeat:
        α ← softmax(K W_q s / √d)                  # 2
        c ← Σⱼ αⱼ vⱼ                               # 3
        s ← decoder LSTM(s, y, c)                  # 4
        y ← most probable action given s
        output y
    until y = <end>`} steps={[
                {
                    en: "The keys and values are computed once for the whole command.",
                    ko: "Key와 value는 명령 전체에 대해 한 번만 계산한다.",
                },
                {
                    en: "The query comes from the previous decoder state. The weights are non-negative and sum to one.",
                    ko: "Query는 이전 decoder state에서 계산한다. Weight는 음이 아니며 합이 1이다.",
                },
                {
                    en: "The context vector is the weighted sum of the values.",
                    ko: "Context vector는 value의 weighted sum이다.",
                },
                {
                    en: "The decoder reads the previous action and the context vector. The end token serves as the first input.",
                    ko: "Decoder는 이전 action과 context vector를 입력으로 받는다. 첫 입력은 end token이다.",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the computation at one output step, and Figure 2 the weights for the complete output. The route shows the
                generated actions executed on a grid.
            </p>} ko={<p>
                그림 1은 한 출력 step의 계산을, 그림 2는 전체 출력의 weight를 나타낸다. 경로 그림은 생성된 action을 격자 위에서 실행한 결과이다.
            </p>}/>
            <CommandLab/>

            <h2>{t("Effect of the Input Length", "입력 길이의 영향")}</h2>
            <T en={<p>
                Two models with hidden dimension 64 were trained for 4,000 steps with teacher forcing on batches of 128 random commands of one to six clauses. The model with
                attention has 65,861 parameters. The two models differ only in the
                context vector, which is set to zero in the model without attention. Table 1 reports the proportion of 1,000 new random commands
                per length for which the entire output is correct. Lengths of seven and eight clauses do not occur in training.
            </p>} ko={<p>
                Hidden dimension이 64인 두 모델을 절이 1~6개인 무작위 명령으로 학습했다. Batch size는 128이고 teacher forcing으로 4,000 step
                학습했다. Attention이 있는 모델의 파라미터는 65,861개이다. 두 모델의 차이는 context 벡터뿐이며, attention이 없는
                모델에서는 이 벡터를 0으로 둔다. 표 1은 길이마다 새로 만든 무작위 명령 1,000개 중 출력 전체가 정답과 일치한 비율이다. 일곱 절과 여덟 절은 학습에 나오지 않은 길이이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Exact-match accuracy by number of clauses", "표 1. 절의 수에 따른 exact-match accuracy")}</caption>
                <thead><tr><th>{t("clauses", "절의 수")}</th>{[1, 2, 3, 4, 5, 6, 7, 8].map((n) => <th key={n}>{n}</th>)}</tr></thead>
                <tbody>
                    <tr><th>{t("without attention", "attention 없음")}</th><td>1.000</td><td>1.000</td><td>0.998</td><td>0.967</td><td>0.833</td><td>0.613</td><td>0.278</td><td>0.087</td></tr>
                    <tr><th>{t("with attention", "attention 있음")}</th><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td><td>0.954</td><td>0.515</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Without attention, accuracy decreases with length even within the training range, as expected from the fixed-length bottleneck.
                With attention, all commands of up to six clauses are translated correctly. Beyond the training range the accuracy of both models
                decreases. Attention removes the bottleneck but does not guarantee generalization to longer inputs. Each model was trained with a
                single random seed.
            </p>} ko={<p>
                Attention이 없으면 학습 범위 안에서도 길이에 따라 정확도가 감소하며, 이는 fixed-length bottleneck에서 예상되는 결과이다. Attention이 있으면 여섯 절
                이하의 명령을 모두 정확히 번역한다. 학습 범위를 벗어나면 두 모델 모두 정확도가 감소한다. Attention은 bottleneck을 제거하지만 더 긴 입력에 대한 일반화를 보장하지는
                않는다. 각 모델은 하나의 random seed로 학습했다.
            </p>}/>

            <h2>{t("Interpretation of the Weights", "Weight의 해석")}</h2>
            <T en={<p>
                The weights in Figure 2 resemble an alignment between actions and words, but no alignment was provided in training. Two
                qualifications apply. An encoder state <M x="h_j"/> summarizes all words up to <M x="j"/>, so a large weight on position{" "}
                <M x="j"/> does not imply that only the word <M x="x_j"/> was used. In addition, a weight describes how much of a value enters the
                sum and not the effect of the word on the output. Jain and Wallace (2019) found that learned weights often do not correlate with
                gradient-based measures of importance and that different weights can give the same prediction. Wiegreffe and Pinter (2019) object that
                the conclusion depends on the definition of explanation and propose tests of when the weights are informative.
            </p>} ko={<p>
                그림 2의 weight는 action과 단어 사이의 alignment와 비슷한 형태를 보이지만, 학습에 alignment 정보를 제공하지는 않았다. 해석에는 두 가지를 유의해야 한다.
                Encoder state <M x="h_j"/>는 <M x="j"/>까지의 모든 단어를 요약하므로, 위치 <M x="j"/>의 weight가 크다고 해서 단어{" "}
                <M x="x_j"/>만 사용했다고 볼 수 없다. 또한 weight는 value가 합에 들어가는 비율이며, 그 단어가 출력에 미치는 영향과 같지 않다. Jain과
                Wallace(2019)는 학습된 weight가 gradient로 구한 중요도와 상관이 없는 경우가 많고, 서로 다른 weight에서 같은 예측이 나올 수 있음을
                보였다. Wiegreffe와 Pinter(2019)는 이 결론이 explanation의 정의에 의존한다고 반박하고, weight가 유용한 정보를 주는 조건을 확인하는
                실험을 제안했다.
            </p>}/>

            <h2>Multi-Head Attention</h2>
            <T en={<p>
                One attention operation returns one weighted average. If an output step needs information from two words, the average mixes their
                values. For the values <M x="(1, 0)"/> and <M x="(0, 1)"/> with equal weights, the result <M x="(0.5, 0.5)"/> is the same as for
                one word with that value. Multi-head attention (Vaswani et al., 2017) computes several attention operations with separate projections and concatenates their results:
            </p>} ko={<p>
                Attention 연산 하나는 가중평균 하나를 낸다. 한 출력 step에 두 단어의 정보가 필요하면 평균에서 두 value가 섞인다. Value{" "}
                <M x="(1, 0)"/>과 <M x="(0, 1)"/>에 같은 weight를 주면 결과는 <M x="(0.5, 0.5)"/>이며, value가 이 값인 단어 하나를 읽은 결과와 구별되지
                않는다. Multi-head attention(Vaswani et al., 2017)은 서로 다른 projection을 사용하는 여러 attention 연산의 결과를 이어 붙인다.
            </p>}/>
            <Equation x="\begin{aligned} \operatorname{head}_i &= \operatorname{Attention}\big(Q W_q^{(i)},\, K W_k^{(i)},\, V W_v^{(i)}\big) \\ \operatorname{MultiHead}(Q, K, V) &= \big[\operatorname{head}_1; \dots; \operatorname{head}_H\big]\, W_o \end{aligned}" terms={[
                ["\\operatorname{head}_i", t("new term: output of the i-th attention operation", "새로 추가된 항. i번째 attention 연산의 출력")],
                ["H", t("number of heads", "head의 수")],
                ["W_q^{(i)}, W_k^{(i)}, W_v^{(i)}", t("projections of head i, usually to dimension d / H", "head i의 projection. 보통 d / H차원으로 보낸다")],
                ["W_o", t("output projection", "출력 projection")],
                ["Q, K, V", t("queries, keys and values, one row per position", "query, key, value. 위치마다 한 행")],
            ]}/>
            <T en={<p>
                With <M x="d/H"/> dimensions per head, the cost and the number of parameters are about the same as for one head of dimension{" "}
                <M x="d"/>. The model on this page has a single head, and the transformer page examines several.
            </p>} ko={<p>
                Head마다 <M x="d/H"/>차원을 사용하면 계산량과 파라미터 수는 <M x="d"/>차원 head 하나와 거의 같다. 이 페이지의 모델에는 head가 하나이며,
                여러 head는 transformer 페이지에서 분석한다.
            </p>}/>

            <h2>{t("Computational Cost and Memory", "계산량과 메모리")}</h2>
            <T en={<p>
                For an input of length <M x="n"/> and an output of length <M x="m"/>, there are <M x="nm"/> scores, each an inner product
                of dimension <M x="d"/>. Attention therefore adds <M x="O(nmd)"/> operations, and the projections add{" "}
                <M x="O((n + m)d^2)"/> if the keys and values are computed once per input. Training stores all <M x="nm"/> weights for the backward pass. Generation
                needs only the weights of the current step but has to retain the <M x="n"/> keys and values, whereas a model without attention retains one state. In
                self-attention <M x="m = n"/>, so time and memory grow quadratically with the length. The numpy implementation below recomputes keys and values at each output step to keep the
                code short. The TypeScript implementation applies <M x="W_k^{\top}"/> to the query and <M x="W_v"/> to the weighted sum of the
                encoder states, which gives the same result with three matrix-vector products per step.
            </p>} ko={<p>
                입력의 길이가 <M x="n"/>, 출력의 길이가 <M x="m"/>이면 score는 <M x="nm"/>개이고, 각각 <M x="d"/>차원 벡터의 내적이다. 따라서
                attention에는 <M x="O(nmd)"/>의 연산이 추가된다. Key와 value를 입력마다 한 번만 계산하면 projection에는{" "}
                <M x="O((n + m)d^2)"/>가 필요하다. 학습할 때는 backward pass를 위해 weight <M x="nm"/>개를 모두 저장한다. 생성할 때는 현재 step의
                weight만 필요하지만 key와 value <M x="n"/>개를 유지해야 한다. Attention이 없는 모델은 상태 하나만 유지한다. Self-attention에서는{" "}
                <M x="m = n"/>이므로 계산 시간과 메모리가 길이의 제곱에 비례한다. 아래의 numpy 구현은 코드를 간결하게 하기 위해 출력 step마다 key와
                value를 다시 계산한다. TypeScript 구현은 <M x="W_k^{\top}"/>을 query에, <M x="W_v"/>를 encoder state의 weighted sum에
                적용한다. 결과는 같으며 step마다 행렬과 벡터의 곱이 세 번 필요하다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                The encoder and decoder on this page are still recurrent, so their states must be computed in order. The transformer replaces
                recurrence with self-attention, which allows all positions to be processed in parallel during training.
            </p>} ko={<p>
                이 페이지의 encoder와 decoder는 여전히 recurrent 구조이므로 상태를 순서대로 계산해야 한다. Transformer는 recurrence를
                self-attention으로 대체하여, 학습할 때 모든 위치를 병렬로 처리한다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/attention/seq2seq.py", code: python}, {path: "python/ai/attention/commands.py", code: commands},
                {path: "document/src/engine/seq2seq.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>I. Sutskever, O. Vinyals, Q. V. Le, <a href="https://arxiv.org/abs/1409.3215">Sequence to Sequence Learning with Neural Networks</a>, 2014.</li>
                <li>D. Bahdanau, K. Cho, Y. Bengio, <a href="https://arxiv.org/abs/1409.0473">Neural Machine Translation by Jointly Learning to Align and Translate</a>, 2014.</li>
                <li>M.-T. Luong, H. Pham, C. D. Manning, <a href="https://arxiv.org/abs/1508.04025">Effective Approaches to Attention-based Neural Machine Translation</a>, 2015.</li>
                <li>A. Vaswani et al., <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, 2017.</li>
                <li>J. Lee, Y. Lee, J. Kim, A. R. Kosiorek, S. Choi, Y. W. Teh, <a href="https://arxiv.org/abs/1810.00825">Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks</a>, ICML 2019.</li>
                <li>S. Jain, B. C. Wallace, <a href="https://arxiv.org/abs/1902.10186">Attention is not Explanation</a>, 2019.</li>
                <li>S. Wiegreffe, Y. Pinter, <a href="https://arxiv.org/abs/1908.04626">Attention is not not Explanation</a>, 2019.</li>
                <li>B. M. Lake, M. Baroni, <a href="https://arxiv.org/abs/1711.00350">Generalization without Systematicity: On the Compositional Skills of Sequence-to-Sequence Recurrent Networks</a>, 2017.</li>
            </ul>
        </>
    )
}

export default Attention
