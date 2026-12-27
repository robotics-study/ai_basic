import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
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
                2014). This page formulates scaled dot-product attention, examines the alignment learned by a small sequence-to-sequence
                model, and measures its effect on accuracy as the input grows longer.
            </p>} ko={<p>
                Attention은 벡터의 집합에 대한 가중합으로 출력을 계산하며, 이때 weight는 현재의 query에 따라 정해진다. 기계 번역에서 encoder와 decoder 사이의
                fixed-length vector를 없애기 위해 도입되었다(Bahdanau et al., 2014). 이 페이지에서는 scaled dot-product attention을 정식화하고,
                작은 sequence-to-sequence 모델이 학습한 alignment를 분석한 뒤, 입력이 길어질 때 정확도에 미치는 영향을 측정한다.
            </p>}/>

            <h2>{t("The Fixed-Length Bottleneck", "Fixed-length vector의 bottleneck")}</h2>
            <T en={<p>
                A sequence-to-sequence model consists of an encoder that reads the input <M x="x_1, \dots, x_n"/> and a decoder that generates the
                output <M x="y_1, \dots, y_m"/>. Without attention, the decoder receives only the final encoder state (Sutskever et al., 2014):
            </p>} ko={<p>
                Sequence-to-sequence 모델은 입력 <M x="x_1, \dots, x_n"/>을 읽는 encoder와 출력 <M x="y_1, \dots, y_m"/>을 생성하는 decoder로
                이루어진다. Attention이 없으면 decoder는 encoder의 마지막 상태만 전달받는다(Sutskever et al., 2014).
            </p>}/>
            <Equation x="h_j = \operatorname{LSTM}(h_{j-1}, x_j), \qquad s_0 = h_n, \qquad s_t = \operatorname{LSTM}(s_{t-1}, y_{t-1})" terms={[
                ["x_j", t("j-th input word", "j번째 입력 단어")],
                ["h_j", t("encoder state after word j", "단어 j까지 읽은 encoder state")],
                ["n", t("number of input words", "입력 단어의 수")],
                ["s_t", t("decoder state at output step t", "출력 step t의 decoder state")],
                ["y_{t-1}", t("previously generated symbol", "직전에 생성한 symbol")],
            ]}/>
            <T en={<p>
                The dimension of <M x="h_n"/> does not depend on <M x="n"/>, so all information about the input must be stored in a vector of
                constant size. The capacity required grows with the length of the input, and accuracy decreases for long inputs.
            </p>} ko={<p>
                <M x="h_n"/>의 차원은 <M x="n"/>과 무관하므로 입력에 관한 모든 정보를 일정한 크기의 벡터에 저장해야 한다. 필요한 용량은 입력의
                길이에 따라 증가하며, 긴 입력에서는 정확도가 감소한다.
            </p>}/>

            <h2>Scaled Dot-Product Attention</h2>
            <T en={<p>
                Attention retains every encoder state. At each output step the previous decoder state is mapped to a query, and the encoder states
                are mapped to keys and values. The inner product of query and key measures relevance, and a softmax converts the scores into
                weights:
            </p>} ko={<p>
                Attention은 모든 encoder state를 유지한다. 출력 step마다 이전 decoder state를 query로, encoder state를 key와 value로 변환한다.
                Query와 key의 내적이 관련성을 나타내고, softmax가 이 score를 weight로 바꾼다.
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

            <h2>{t("The Scaling Factor", "Scaling factor의 역할")}</h2>
            <T en={<p>
                Suppose that the components of <M x="q"/> and <M x="k"/> are independent with mean 0 and variance 1. Then each product{" "}
                <M x="q_i k_i"/> has mean 0 and variance 1, and
            </p>} ko={<p>
                <M x="q"/>와 <M x="k"/>의 성분이 서로 독립이고 평균이 0, 분산이 1이라고 가정하자. 그러면 각 곱 <M x="q_i k_i"/>의 평균은 0,
                분산은 1이고 다음이 성립한다.
            </p>}/>
            <Equation x="\operatorname{Var}\!\left( q^{\top} k \right) = \sum_{i=1}^{d} \operatorname{Var}(q_i k_i) = d \quad \Longrightarrow \quad \operatorname{Var}\!\left( \frac{q^{\top} k}{\sqrt{d}} \right) = 1" terms={[
                ["q, k", t("query and key", "query와 key")],
                ["q_i, k_i", t("their i-th components", "각각의 i번째 성분")],
                ["d", t("dimension of the two vectors", "두 벡터의 차원")],
            ]}/>
            <T en={<p>
                Without scaling, the magnitude of the scores grows with <M x="d"/>. The softmax then approaches a one-hot vector, where its
                gradient is close to zero (Vaswani et al., 2017).
            </p>} ko={<p>
                Scaling이 없으면 score의 크기가 <M x="d"/>와 함께 증가한다. 그러면 softmax의 출력이 one-hot 벡터에 가까워지고, 이 영역에서 softmax의
                gradient는 0에 가깝다(Vaswani et al., 2017).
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
                Two models with hidden dimension 64 were trained for 4,000 steps on random commands of one to six clauses. They differ only in the
                context vector, which is set to zero in the model without attention. Table 1 reports the proportion of 1,000 new random commands
                per length for which the entire output is correct. Lengths of seven and eight clauses do not occur in training.
            </p>} ko={<p>
                Hidden dimension이 64인 두 모델을 절이 1~6개인 무작위 명령으로 4,000 step 학습했다. 두 모델의 차이는 context 벡터뿐이며, attention이 없는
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
                decreases. Attention removes the bottleneck but does not guarantee generalisation to longer inputs. Each model was trained with a
                single random seed.
            </p>} ko={<p>
                Attention이 없으면 학습 범위 안에서도 길이에 따라 정확도가 감소하며, 이는 fixed-length bottleneck에서 예상되는 결과이다. Attention이 있으면 여섯 절
                이하의 명령을 모두 정확히 번역한다. 학습 범위를 벗어나면 두 모델 모두 정확도가 감소한다. Attention은 bottleneck을 제거하지만 더 긴 입력에 대한 일반화를 보장하지는
                않는다. 각 모델은 하나의 random seed로 학습했다.
            </p>}/>

            <h2>{t("Interpretation of the Weights", "Weight의 해석")}</h2>
            <T en={<p>
                The weights in Figure 2 resemble an alignment between actions and words, but no alignment was provided in training. Two
                qualifications apply. An encoder state <M x="h_j"/> summarises all words up to <M x="j"/>, so a large weight on position{" "}
                <M x="j"/> does not imply that only the word <M x="x_j"/> was used. In addition, a weight describes how much of a value enters the
                sum and not the effect of the word on the output.
            </p>} ko={<p>
                그림 2의 weight는 action과 단어 사이의 alignment와 비슷한 형태를 보이지만, 학습에 alignment 정보를 제공하지는 않았다. 해석에는 두 가지를 유의해야 한다.
                Encoder state <M x="h_j"/>는 <M x="j"/>까지의 모든 단어를 요약하므로, 위치 <M x="j"/>의 weight가 크다고 해서 단어{" "}
                <M x="x_j"/>만 사용했다고 볼 수 없다. 또한 weight는 value가 합에 들어가는 비율이며, 그 단어가 출력에 미치는 영향과 같지 않다.
            </p>}/>

            <h2>{t("Variants and Cost", "변형과 계산량")}</h2>
            <T en={<ul>
                <li><strong>Additive attention.</strong> Bahdanau et al. (2014) computed the score with a small feed-forward network. The dot
                    product (Luong et al., 2015) requires only matrix multiplication and is faster in practice.</li>
                <li><strong>Cross-attention and self-attention.</strong> When queries and keys come from different sequences, as here, the
                    operation is called cross-attention. In self-attention they come from the same sequence.</li>
                <li><strong>Cost.</strong> The number of scores is <M x="nm"/> for an input of length <M x="n"/> and an output of length{" "}
                    <M x="m"/>.</li>
            </ul>} ko={<ul>
                <li><strong>Additive attention.</strong> Bahdanau et al.(2014)은 작은 feed-forward network로 score를 계산했다. 내적(Luong et al.,
                    2015)은 행렬 곱셈만으로 계산되어 실제로 더 빠르다.</li>
                <li><strong>Cross-attention과 self-attention.</strong> 이 페이지처럼 query와 key가 서로 다른 sequence에서 나오면
                    cross-attention이라 하고, 같은 sequence에서 나오면 self-attention이라 한다.</li>
                <li><strong>계산량.</strong> 입력의 길이가 <M x="n"/>, 출력의 길이가 <M x="m"/>일 때 score의 수는 <M x="nm"/>이다.</li>
            </ul>}/>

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
                <li>B. M. Lake, M. Baroni, <a href="https://arxiv.org/abs/1711.00350">Generalization without Systematicity: On the Compositional Skills of Sequence-to-Sequence Recurrent Networks</a>, 2017.</li>
            </ul>
        </>
    )
}

export default Attention
