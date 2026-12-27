import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import SequenceLab from "../views/SequenceLab"
import python from "../../../python/ai/sequence/lstm.py?raw"
import typescript from "../engine/lstm.ts?raw"

const Lstm = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Long Short-Term Memory (LSTM) is a recurrent architecture that mitigates the vanishing gradient by introducing a cell state with
                an additive update and multiplicative gates (Hochreiter &amp; Schmidhuber, 1997). This page presents the formulation with a
                forget gate (Gers et al., 2000), analyses the gradient along the cell state, and compares an LSTM and an RNN of equal hidden
                dimension trained on the same corpus.
            </p>} ko={<p>
                LSTM(Long Short-Term Memory)은 덧셈으로 갱신되는 cell state와 곱셈 gate를 도입하여 vanishing gradient를 완화하는 recurrent
                구조이다(Hochreiter &amp; Schmidhuber, 1997). 이 페이지에서는 forget gate를 포함한 형태(Gers et al., 2000)를 정식화하고, cell
                state를 따라 전파되는 gradient를 분석한 뒤, 같은 corpus로 학습한 같은 차원의 RNN과 비교한다.
            </p>}/>

            <h2>{t("Formulation", "정식화")}</h2>
            <T en={<p>
                The LSTM maintains a cell state <M x="c_t"/> in addition to the hidden state <M x="h_t"/>. Three gates with values in{" "}
                <M x="(0, 1)"/> are computed from the current input and the previous hidden state:
            </p>} ko={<p>
                LSTM은 hidden state <M x="h_t"/>와 별도로 cell state <M x="c_t"/>를 유지한다. 값이 <M x="(0, 1)"/>에 속하는 gate 세 개를 현재
                입력과 이전 hidden state로 계산한다.
            </p>}/>
            <Equation x="\begin{aligned} f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) \\ i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) \\ o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) \\ g_t &= \tanh(W_g x_t + U_g h_{t-1} + b_g) \\ c_t &= f_t \odot c_{t-1} + i_t \odot g_t \\ h_t &= o_t \odot \tanh(c_t) \end{aligned}" terms={[
                ["x_t", t("input at step t, a one-hot vector", "step t의 입력. one-hot 벡터")],
                ["h_t", t("hidden state at step t", "step t의 hidden state")],
                ["c_t", t("new term: cell state at step t", "새로 추가된 항. step t의 cell state")],
                ["f_t", t("new term: forget gate, the fraction of the previous cell state that is retained", "새로 추가된 항. forget gate. 이전 cell state를 유지하는 비율")],
                ["i_t", t("new term: input gate, the fraction of the candidate that is written", "새로 추가된 항. input gate. candidate를 cell state에 더하는 비율")],
                ["o_t", t("new term: output gate, the fraction of the cell state that is exposed", "새로 추가된 항. output gate. cell state를 출력하는 비율")],
                ["g_t", t("candidate values", "candidate")],
                ["W_*, U_*, b_*", t("separate weights and biases for f, i, o and g", "f, i, o, g 각각의 weight와 bias")],
                ["\\sigma", t("logistic sigmoid", "logistic sigmoid 함수")],
                ["\\odot", t("element-wise product", "element-wise product")],
            ]}/>
            <T en={<p>
                When <M x="f_t = 1"/> and <M x="i_t = 0"/> for some component, that component of the cell state is preserved exactly. In an RNN the
                state is transformed by <M x="U"/> and tanh at every step, and no comparable identity mapping is available through a gate.
            </p>} ko={<p>
                어떤 성분에서 <M x="f_t = 1"/>이고 <M x="i_t = 0"/>이면 cell state의 해당 성분은 정확히 보존된다. RNN의 상태는 매 step{" "}
                <M x="U"/>와 tanh로 변환되며, gate를 통해 identity mapping이 되는 경우가 없다.
            </p>}/>

            <h2>{t("Gradient Along the Cell State", "Cell state를 따르는 gradient")}</h2>
            <T en={<p>
                Consider only the path through the cell state and treat the gates as constants. Since the update is additive,{" "}
                <M x="\partial c_s / \partial c_{s-1} = \operatorname{diag}(f_s)"/>, and therefore
            </p>} ko={<p>
                Cell state를 통과하는 경로만 고려하고 gate를 상수로 취급하자. 갱신이 덧셈이므로{" "}
                <M x="\partial c_s / \partial c_{s-1} = \operatorname{diag}(f_s)"/>이고, 따라서 다음이 성립한다.
            </p>}/>
            <Equation x="\left. \frac{\partial c_T}{\partial c_t} \right|_{\text{cell path}} = \operatorname{diag}\!\left( \prod_{s=t+1}^{T} f_s \right)" terms={[
                ["c_T, c_t", t("cell states at steps T and t < T", "step T와 step t < T의 cell state")],
                ["f_s", t("forget gate at step s, multiplied element-wise", "step s의 forget gate. 원소별로 곱한다")],
                ["\\operatorname{diag}", t("diagonal matrix formed from a vector", "벡터로 만든 대각행렬")],
            ]}/>
            <T en={<p>
                The expression contains no repeated product of <M x="U"/>. Components whose forget gate remains close to 1 transmit the gradient
                with little attenuation, and the gates themselves are learned. Since <M x="f_s < 1"/>, the product still decays, so the
                vanishing gradient is mitigated and not eliminated. The complete gradient also includes the paths through the gates and the
                hidden state, and the measurements below include all of them.
            </p>} ko={<p>
                이 식에는 <M x="U"/>의 반복 곱이 없다. Forget gate가 1에 가깝게 유지되는 성분은 gradient를 거의 감쇠 없이 전달하며, gate의 값은 학습으로
                정해진다. <M x="f_s < 1"/>이므로 곱은 여전히 감소한다. 따라서 vanishing gradient는 완화될 뿐 제거되지는 않는다. 전체 gradient에는 gate와 hidden state를 통과하는 경로도 포함되며, 아래의 측정값은 모든 경로를 포함한다.
            </p>}/>

            <Algorithm code={`def lstm_step(x, h, c):
    f, i, o ← σ(W x + U h + b)   for each gate     # 1
    g ← tanh(W_g x + U_g h + b_g)                  # 2
    c ← f ⊙ c + i ⊙ g                              # 3
    h ← o ⊙ tanh(c)                                # 4
    return h, c`} steps={[
                {
                    en: "Each gate has its own weights and takes values between 0 and 1.",
                    ko: "Gate마다 weight가 따로 있으며 값은 0과 1 사이이다.",
                },
                {
                    en: "The candidate values are computed from the same inputs.",
                    ko: "같은 입력에서 candidate value를 계산한다.",
                },
                {
                    en: "The cell state is updated by addition. The forget gate scales the old content and the input gate scales the candidate.",
                    ko: "Cell state는 덧셈으로 갱신한다. Forget gate는 이전 내용에, input gate는 candidate에 곱한다.",
                },
                {
                    en: "The output gate selects the part of the cell state that the next step and the output layer read.",
                    ko: "Output gate는 cell state 가운데 다음 step과 output layer가 읽을 부분을 정한다.",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the layers of the network at one time step. The chart compares the two models by the norm of the
                gradient of the loss with respect to the state at different time steps, divided by its value at the last step. The state is{" "}
                <M x="h_t"/> for the RNN and the cell state <M x="c_t"/> for the LSTM.
            </p>} ko={<p>
                그림 1은 한 time step에서의 layer 구조이다. 그래프는 loss의 상태에 대한 gradient의 norm을 time step별로 구하고 마지막 step의 값으로
                나누어 두 모델을 비교한다. 상태는 RNN에서 <M x="h_t"/>, LSTM에서 cell state <M x="c_t"/>이다.
            </p>}/>
            <SequenceLab kind="lstm"/>

            <h2>{t("Comparison with the RNN", "RNN과의 비교")}</h2>
            <T en={<p>
                Both models have hidden dimension 256 and were trained for 6,000 steps on the same data with the same optimiser
                settings. Table 1 reports the median of this ratio over 100 random windows of 100 characters from held-out
                text, with the actual next character as the target.
            </p>} ko={<p>
                두 모델의 hidden dimension은 256으로 같고, 같은 데이터와 같은 optimizer 설정으로 6,000 step 학습했다. 표 1은 학습에 사용하지 않은 글에서 무작위로
                추출한 길이 100의 구간 100개에 대해, 실제 다음 글자를 target으로 측정한 이 비율의 중앙값이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Median gradient norm by distance, divided by its value at the last step", "표 1. 거리에 따른 gradient norm의 중앙값. 마지막 step의 값으로 나눔")}</caption>
                <thead><tr><th>{t("distance (characters)", "거리(글자 수)")}</th><th>5</th><th>10</th><th>20</th><th>40</th><th>80</th></tr></thead>
                <tbody>
                    <tr><th>RNN</th><td>0.34</td><td>0.12</td><td>0.021</td><td>0.0005</td><td>&lt; 0.0001</td></tr>
                    <tr><th>LSTM</th><td>0.39</td><td>0.17</td><td>0.062</td><td>0.024</td><td>0.0083</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The held-out loss is 0.845 nats per character for the LSTM and 0.989 for the RNN. The comparison controls for hidden dimension and
                not for model size. The LSTM has 306,722 parameters and the RNN 83,234, so the difference in loss cannot be attributed to the
                gating mechanism alone. Each model was trained with a single random seed.
            </p>} ko={<p>
                학습에 사용하지 않은 글에서의 loss는 글자당 LSTM이 0.845 nat, RNN이 0.989 nat이다. 이 비교는 hidden dimension을 통제한 것이며 모델 크기를
                통제한 것은 아니다. 파라미터 수는 LSTM이 306,722개, RNN이 83,234개이므로 loss의 차이를 gating mechanism만의 효과로 해석할 수 없다. 각 모델은
                하나의 random seed로 학습했다.
            </p>}/>

            <h2>{t("Variants and Initialisation", "변형과 initialization")}</h2>
            <T en={<ul>
                <li><strong>Forget gate.</strong> The original formulation had no forget gate. Gers et al. (2000) introduced it so that the cell
                    state can be reset when processing continual input.</li>
                <li><strong>GRU.</strong> The gated recurrent unit (Cho et al., 2014) merges the cell state and the hidden state and uses two
                    gates. Its recurrent layer has three quarters of the parameters of an LSTM layer of equal dimension.</li>
                <li><strong>Forget bias.</strong> Initialising <M x="b_f"/> to a positive value such as 1 keeps the forget gate open early in
                    training. The model on this page uses the default initialisation of PyTorch and does not apply this technique.</li>
            </ul>} ko={<ul>
                <li><strong>Forget gate.</strong> 최초의 정식화에는 forget gate가 없었다. Gers et al.(2000)은 연속된 입력을 처리하는 동안 cell
                state를 reset할 수 있도록 forget gate를 도입했다.</li>
                <li><strong>GRU.</strong> Gated recurrent unit(Cho et al., 2014)은 cell state와 hidden state를 통합하고 gate 두 개를 사용한다.
                    차원이 같을 때 recurrent layer의 파라미터 수는 LSTM의 4분의 3이다.</li>
                <li><strong>Forget bias.</strong> <M x="b_f"/>를 1과 같은 양수로 초기화하면 학습 초기에 forget gate가 열린 상태로 유지된다. 이
                    페이지의 모델은 PyTorch의 기본 초기화를 사용했으며 이 기법은 적용하지 않았다.</li>
            </ul>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                The entire prefix is still compressed into vectors of fixed dimension, and computation remains sequential in time. Attention
                addresses both limitations by retaining all previous states and computing a weighted combination of them.
            </p>} ko={<p>
                과거의 입력 전체는 여전히 고정된 차원의 벡터로 압축되며, 계산은 시간 순서대로만 진행할 수 있다. Attention은 이전 상태를 모두
                유지하고 그 가중합을 계산하는 방식으로 두 한계를 다룬다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/sequence/lstm.py", code: python}, {path: "document/src/engine/lstm.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>S. Hochreiter, J. Schmidhuber, <a href="https://doi.org/10.1162/neco.1997.9.8.1735">Long Short-Term Memory</a>, Neural Computation, 1997.</li>
                <li>F. A. Gers, J. Schmidhuber, F. Cummins, <a href="https://doi.org/10.1162/089976600300015015">Learning to Forget: Continual Prediction with LSTM</a>, Neural Computation, 2000.</li>
                <li>K. Cho et al., <a href="https://arxiv.org/abs/1406.1078">Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation</a>, 2014.</li>
            </ul>
        </>
    )
}

export default Lstm
