import {T, useLang, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import ReasoningLab from "../views/ReasoningLab"
import SamplingChart from "../views/SamplingChart"
import python from "../../../python/ai/language/reasoning.py?raw"
import training from "../../../python/ai/language/train_reasoning.py?raw"
import typescript from "../engine/reasoning.ts?raw"

const RL = "https://robotics-study.github.io/reinforce_learning_basic/algo"

const Reasoning = () => {
    const t = useTr()
    const query = useLang() === "ko" ? "?lang=ko" : ""
    return (
        <>
            <T en={<p>
                A language model can write intermediate steps before its answer, and it can answer the same question many times. Both use additional computation after training, called test-time compute. This page states what intermediate tokens add to a model
                of fixed depth, and derives how the accuracy of best-of-N selection, majority voting and search depends on the number of samples and on the quality of the verifier. A small transformer that adds numbers illustrates each result with measured values.
            </p>} ko={<p>
                Language model은 답을 내기 전에 중간 단계를 쓸 수 있고, 같은 질문에 여러 번 답할 수도 있다. 둘 다 학습이 끝난 뒤에 계산을 더 쓰는 방법이며 이를 test-time compute라고 한다. 이 페이지에서는 깊이가 고정된 모델에 중간 token이 무엇을 더하는지 밝히고,
                best-of-N, majority vote, search의 정확도가 sample의 수와 verifier의 품질에 어떻게 의존하는지 유도한다. 덧셈을 하는 작은 transformer에서 측정한 값으로 각 결과를 확인한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Let <M x="x"/> be a problem with one correct answer <M x="y^\star"/>. A model without intermediate steps samples the answer from <M x="p_\theta(y \mid x)"/>. A model with intermediate steps first samples a token sequence{" "}
                <M x="z"/> and then the answer. The probability of an answer is a sum over all sequences <M x="z"/>:
            </p>} ko={<p>
                <M x="x"/>를 정답 <M x="y^\star"/>가 하나인 문제라 하자. 중간 단계가 없는 모델은 <M x="p_\theta(y \mid x)"/>에서 답을 뽑는다. 중간 단계가 있는 모델은 먼저 token sequence <M x="z"/>를 뽑고 그다음에 답을 뽑는다. 답의 확률은 모든{" "}
                <M x="z"/>에 대한 합이다.
            </p>}/>
            <Equation x="p_\theta(y \mid x) = \sum_{z} p_\theta(z \mid x)\, p_\theta(y \mid x, z), \qquad p = p_\theta(y^\star \mid x)" terms={[
                ["x, y", t("problem and answer", "문제와 답")],
                ["z", t("new term: intermediate tokens, a reasoning path", "새로 추가된 항. 중간 token. Reasoning path")],
                ["y^\\star", t("correct answer", "정답")],
                ["p", t("probability that one sample is correct. It depends on the problem", "sample 하나가 정답일 확률. 문제마다 다르다")],
            ]}/>
            <T en={<p>
                Two questions follow. Which functions become computable if <M x="z"/> is allowed? And given a model that can draw samples, how should a budget of <M x="N"/> samples be used?
            </p>} ko={<p>
                여기에서 두 가지 문제가 나온다. <M x="z"/>를 허용하면 어떤 함수를 더 계산할 수 있는가? 그리고 sample을 뽑을 수 있는 모델이 주어졌을 때 <M x="N"/>개의 sample을 어떻게 이용해야 하는가?
            </p>}/>

            <h2>Chain of Thought</h2>
            <Definition title="chain of thought">
                <T en={<p>
                    A chain of thought is a sequence of intermediate steps that a language model writes between the problem and the answer (Wei et al., 2022). The steps are ordinary tokens of the output, so every later token can read them by attention.
                </p>} ko={<p>
                    Chain of thought는 language model이 문제와 답 사이에 쓰는 중간 단계의 sequence이다(Wei et al., 2022). 각 단계는 출력의 일반 token이므로 이후의 모든 token이 attention으로 읽을 수 있다.
                </p>}/>
            </Definition>
            <T en={<p>
                Nye et al. (2021) trained models to write such steps for arithmetic and programs and called the format a scratchpad. Wei et al. (2022) obtained them from large pretrained models by placing a few worked solutions in the prompt, and Kojima et al.
                (2022) by the instruction &ldquo;Let&apos;s think step by step&rdquo;. In these cases the weights are not changed. The model of this page is trained on one of two formats for the sum of two numbers with 5 digits:
            </p>} ko={<p>
                Nye et al.(2021)은 산술과 프로그램 실행에서 이러한 단계를 쓰도록 모델을 학습하고 이 형식을 scratchpad라고 불렀다. Wei et al.(2022)은 풀이 예시 몇 개를 prompt에 넣어, Kojima et al.(2022)은 &ldquo;Let&apos;s think step by step&rdquo;이라는 지시로
                큰 pretrained 모델이 중간 단계를 쓰게 했다. 이 두 경우에는 weight를 바꾸지 않는다. 이 페이지의 모델은 5자리 수 두 개의 덧셈을 다음 두 형식 가운데 하나로 학습한다.
            </p>}/>
            <pre className="pseudocode" tabIndex={0}><code>{`${t("answer only", "답만 출력")}   48215+17390=065605.
scratchpad    48215+17390=5+0+0=05,1+9+0=10,2+3+1=06,8+7+0=15,4+1+1=06,065605.`}</code></pre>
            <T en={<p>
                Each step adds two digits and the carry of the step before it, lowest digits first. The two digits after the equals sign are the new carry and the digit of the sum.
            </p>} ko={<p>
                각 단계는 가장 낮은 자리부터 차례로 두 숫자와 앞 단계의 carry를 더한다. 등호 다음의 두 숫자는 새로운 carry와 합의 숫자이다.
            </p>}/>

            <h2>{t("What Intermediate Tokens Add", "중간 token이 더하는 것")}</h2>
            <T en={<p>
                A transformer with <M x="L"/> blocks applies <M x="L"/> layers one after another to produce a token, regardless of the difficulty of the problem. If it writes <M x="m"/> intermediate tokens, the token computed in one step is an input of the next step. The
                longest sequence of dependent layers then grows from <M x="L"/> to <M x="(m + 1)L"/>. A simple model of computation shows why such a length can be necessary.
            </p>} ko={<p>
                Block이 <M x="L"/>개인 transformer는 문제의 난이도와 관계없이 token 하나를 만들 때 layer <M x="L"/>개를 차례로 적용한다. 중간 token <M x="m"/>개를 쓰면 한 step에서 계산한 token이 다음 step의 입력이 된다. 따라서 서로 의존하는 layer가 이어지는
                최대 길이가 <M x="L"/>에서 <M x="(m + 1)L"/>로 늘어난다. 이 길이가 왜 필요한지는 단순한 계산 모델로 알 수 있다.
            </p>}/>
            <Theorem title={t("depth and dependence on the input", "깊이와 입력에 대한 의존")}>
                <T en={<p>
                    Consider a network of <M x="L"/> layers in which every unit reads at most <M x="k \ge 2"/> units of the layer before it. An output depends on at most <M x="k^L"/> inputs. A function that depends on all <M x="n"/> inputs therefore requires{" "}
                    <M x="L \ge \log_k n"/>. If instead one unit with <M x="k = 2"/> is applied repeatedly and its output is written to a memory that it can read in the next step, <M x="n - 1"/> steps are sufficient for every function of the form{" "}
                    <M x="f(\dots f(f(x_1, x_2), x_3) \dots, x_n)"/>.
                </p>} ko={<p>
                    Layer가 <M x="L"/>개이고 각 unit이 앞 layer의 unit을 최대 <M x="k \ge 2"/>개 읽는 신경망을 생각하자. 출력 하나는 최대 <M x="k^L"/>개의 입력에만 의존한다. 따라서 입력 <M x="n"/>개 모두에 의존하는 함수를 계산하려면{" "}
                    <M x="L \ge \log_k n"/>이어야 한다. 반면 <M x="k = 2"/>인 unit 하나를 반복하여 적용하고, 출력을 다음 step에서 읽을 수 있는 메모리에 적으면, <M x="f(\dots f(f(x_1, x_2), x_3) \dots, x_n)"/> 형태의 모든 함수를 <M x="n - 1"/>번의 step으로 계산할 수
                    있다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    A unit of the first layer depends on at most <M x="k"/> inputs. If units of layer <M x="l"/> depend on at most <M x="k^l"/> inputs, a unit of layer <M x="l + 1"/> reads <M x="k"/> of them and depends on at most <M x="k \cdot k^l"/>. The second
                    claim follows because step <M x="i"/> reads the stored result and <M x="x_{i+1}"/>, and applies <M x="f"/>.
                </p>} ko={<p>
                    첫째 layer의 unit은 최대 <M x="k"/>개의 입력에 의존한다. Layer <M x="l"/>의 unit이 최대 <M x="k^l"/>개의 입력에 의존하면, layer <M x="l + 1"/>의 unit은 그중 <M x="k"/>개를 읽으므로 최대 <M x="k \cdot k^l"/>개에 의존한다. 둘째 명제는 step{" "}
                    <M x="i"/>가 저장된 결과와 <M x="x_{i+1}"/>을 읽고 <M x="f"/>를 적용하므로 성립한다.
                </p>}/>
            </Proof>
            <T en={<>
                <p>
                    Attention reads all positions at once, so this bound does not apply to transformers directly. For them the following results are known. Under standard assumptions of complexity theory, transformers of constant depth and polynomial
                    size cannot output the values of arithmetic expressions directly, whereas a transformer of constant size can do so if it writes the steps (Feng et al., 2023). With a number of intermediate tokens linear in the input length, transformers recognize all regular
                    languages, and with a polynomial number they decide exactly the problems that are solvable in polynomial time (Merrill &amp; Sabharwal, 2023). Li et al. (2024) show that <M x="T"/> steps permit the simulation of Boolean circuits of size <M x="T"/>. All of these are
                    statements about the existence of weights. They do not say that training finds them.
                </p>
                <p>
                    Addition is not such a separating example. The carry into column <M x="i"/> is 1 exactly if <M x="(a \bmod 10^i) + (b \bmod 10^i) \ge 10^i"/>, a single comparison of a weighted sum of the lower digits. A shallow network can compute it with sufficient
                    precision. The experiment therefore measures what a small network learns in a given number of steps, not what it can represent.
                </p>
            </>} ko={<>
                <p>
                    Attention은 모든 위치를 한꺼번에 읽으므로 이 하한은 transformer에 직접 적용되지 않는다. Transformer에 대해서는 다음 결과가 알려져 있다. 복잡도 이론의 표준적인 가정 아래에서, 깊이가 일정하고 크기가 다항식인 transformer는 산술식의 값을 바로 출력할 수 없지만,
                    중간 단계를 쓰면 일정한 크기의 transformer로도 가능하다(Feng et al., 2023). 중간 token의 수가 입력 길이에 선형이면 모든 regular language를 인식할 수 있고, 다항식이면 정확히 다항 시간에 풀 수 있는 문제들을 판정한다(Merrill &amp; Sabharwal, 2023). Li et al.(2024)은 step{" "}
                    <M x="T"/>개로 크기가 <M x="T"/>인 Boolean circuit을 simulation할 수 있음을 보였다. 이 결과들은 모두 그러한 weight가 존재한다는 명제이며, 학습으로 그 weight를 찾는다는 뜻은 아니다.
                </p>
                <p>
                    덧셈은 이러한 차이를 보이는 예가 아니다. 자리 <M x="i"/>로 올라오는 carry는 <M x="(a \bmod 10^i) + (b \bmod 10^i) \ge 10^i"/>일 때 1이며, 이는 아래 자리 숫자의 weighted sum을 한 번 비교하면 알 수 있다. 정밀도가 충분하면 얕은 신경망으로도 계산할 수
                    있다. 따라서 아래 실험은 작은 신경망이 무엇을 나타낼 수 있는지가 아니라 주어진 step 수의 학습으로 무엇을 배우는지를 측정한다.
                </p>
            </>}/>

            <h2>Demo</h2>
            <T en={<p>
                Two transformers with one block, 4 heads and dimension 64 were trained for 5,000 steps with 256 new problems per step. They differ only in the format of the solution. The figure shows samples of one problem.
            </p>} ko={<p>
                Block 1개, head 4개, 차원 64인 transformer 두 개를 step마다 새로운 문제 256개로 5,000 step 학습했다. 두 모델은 풀이의 형식만 다르다. 그림은 문제 하나에 대한 sample을 나타낸다.
            </p>}/>
            <ReasoningLab/>
            <table>
                <caption>{t("Table 1. Accuracy with and without intermediate steps", "표 1. 중간 단계가 있을 때와 없을 때의 정확도")}</caption>
                <thead><tr><th/><th>{t("answer only", "답만 출력")}</th><th>scratchpad</th></tr></thead>
                <tbody>
                    <tr><th>{t("generated tokens", "생성하는 token 수")}</th><td>7</td><td>52</td></tr>
                    <tr><th>{t("1 block, temperature 0", "block 1개, temperature 0")}</th><td>0.885</td><td>1.000</td></tr>
                    <tr><th>{t("1 block, temperature 1", "block 1개, temperature 1")}</th><td>0.796</td><td>1.000</td></tr>
                    <tr><th>{t("1 block, no carry", "block 1개, carry 없음")}</th><td>0.911</td><td>1.000</td></tr>
                    <tr><th>{t("1 block, carry chain of 5", "block 1개, 길이 5인 carry chain")}</th><td>0.863</td><td>1.000</td></tr>
                    <tr><th>{t("2 blocks, temperature 0", "block 2개, temperature 0")}</th><td>0.999</td><td>1.000</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "2,000 random problems with 5-digit numbers, or 1,000 problems for the rows about carries, which are decoded at temperature 0. One training run per entry, equal numbers of steps and problems.",
                "5자리 수의 무작위 문제 2,000개. Carry에 대한 행은 문제 1,000개이고 temperature 0으로 decoding했다. 항목마다 학습 1회이며 step 수와 문제 수는 모두 같다.")}</p>
            <T en={<>
                <p>
                    With one block, the scratchpad raises the accuracy from 0.885 to 1.000. Without it, the accuracy decreases only slightly with the length of the carry chain, so the errors are not caused by long chains alone. A second block has a similar effect as
                    the scratchpad. In this task, intermediate tokens and additional depth can thus replace each other. The scratchpad model writes 52 tokens instead of 7, and its training receives the correct intermediate steps as targets. Both facts are part of the
                    comparison.
                </p>
                <p>
                    Whether a model uses its written steps can be tested by changing them. For 200 problems, the digit of the sum in one step was replaced by a wrong digit, and the model continued from there. For each of the 5 steps, all 200 answers repeated the
                    wrong digit and were otherwise correct. The answer of this model is therefore computed from the written steps. This does not hold for language models in general. Turpin et al. (2023) placed biasing features in the prompt and found answers that followed the
                    bias, while the written explanation did not mention it.
                </p>
            </>} ko={<>
                <p>
                    Block이 하나일 때 scratchpad를 쓰면 정확도가 0.885에서 1.000으로 높아진다. Scratchpad가 없을 때의 정확도는 carry chain이 길어져도 조금만 낮아지므로 긴 chain만이 오류의 원인은 아니다. Block을 하나 더하면 scratchpad와 비슷한 효과가 있다. 즉 이 task에서는
                    중간 token과 깊이가 서로를 대신할 수 있다. Scratchpad 모델은 token을 7개가 아니라 52개 생성하며, 학습에서 올바른 중간 단계를 target으로 받는다. 비교할 때 이 두 가지를 함께 고려해야 한다.
                </p>
                <p>
                    모델이 자신이 쓴 단계를 실제로 이용하는지는 그 단계를 바꾸어 보면 알 수 있다. 문제 200개에서 한 단계의 합 숫자를 틀린 숫자로 바꾸고 이어서 쓰게 했다. 5개 단계 각각에서 200개의 답이 모두 틀린 숫자를 그대로 옮겼고 나머지 숫자는 맞았다. 따라서 이 모델의 답은 적힌
                    단계로부터 계산된다. 일반적인 language model에서는 그렇지 않을 수 있다. Turpin et al.(2023)은 prompt에 답을 한쪽으로 유도하는 특징을 넣었을 때, 모델의 답은 그 영향을 받지만 설명에는 그 특징이 나오지 않는 경우가 있음을 보였다.
                </p>
            </>}/>

            <h2>{t("Best of N and Verifiers", "Best-of-N과 verifier")}</h2>
            <T en={<p>
                Suppose that <M x="N"/> samples are drawn independently for one problem and that a verifier selects one of them. For mathematics with known numerical answers or for programs with tests, the verifier can be exact. Otherwise it is a trained model that
                makes errors (Cobbe et al., 2021). Let it accept a correct answer with probability <M x="\beta"/> and a wrong one with probability <M x="\alpha"/>, independently for each sample.
            </p>} ko={<p>
                한 문제에 대해 <M x="N"/>개의 sample을 독립적으로 뽑고 verifier가 그중 하나를 고른다고 하자. 정답이 알려진 수학 문제나 test가 있는 프로그램에서는 정확한 verifier를 쓸 수 있다. 그 밖의 경우에는 학습한 모델을 쓰며, 이 모델은 틀릴 수 있다(Cobbe et al., 2021). Verifier가
                정답을 확률 <M x="\beta"/>로, 오답을 확률 <M x="\alpha"/>로 받아들이며 sample마다 독립적으로 판정한다고 하자.
            </p>}/>
            <Theorem title="best of N">
                <T en={<p>
                    Return the first accepted sample, or the last sample if none is accepted. With <M x="q = p\beta + (1 - p)\alpha"/>, where <M x="0 < q < 1"/>, the answer is correct with probability
                </p>} ko={<p>
                    처음으로 받아들인 sample을 답으로 하고, 하나도 받아들이지 않으면 마지막 sample을 답으로 하자. <M x="q = p\beta + (1 - p)\alpha"/>이고 <M x="0 < q < 1"/>이면 정답일 확률은 다음과 같다.
                </p>}/>
                <Equation x="P_N = \big(1 - (1 - q)^N\big) \frac{p\beta}{q} + (1 - q)^N\, \frac{p(1 - \beta)}{1 - q}" terms={[
                    ["p", t("probability that one sample is correct", "sample 하나가 정답일 확률")],
                    ["\\beta, \\alpha", t("new term: probabilities that the verifier accepts a correct and a wrong answer", "새로 추가된 항. Verifier가 정답과 오답을 받아들일 확률")],
                    ["q", t("probability that one sample is accepted", "sample 하나를 받아들일 확률")],
                    ["N", t("number of samples", "sample의 수")],
                ]}/>
                <T en={<p>
                    For an exact verifier, <M x="\beta = 1"/> and <M x="\alpha = 0"/>, this is <M x="1 - (1 - p)^N"/>. For <M x="N \to \infty"/> it tends to <M x="p\beta/(p\beta + (1 - p)\alpha)"/>, which is below 1 if <M x="\alpha > 0"/>.
                </p>} ko={<p>
                    정확한 verifier, 즉 <M x="\beta = 1"/>, <M x="\alpha = 0"/>이면 이 값은 <M x="1 - (1 - p)^N"/>이다. <M x="N \to \infty"/>이면 <M x="p\beta/(p\beta + (1 - p)\alpha)"/>에 수렴하며, <M x="\alpha > 0"/>이면 1보다 작다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    At least one sample is accepted with probability <M x="1 - (1 - q)^N"/>. The first accepted sample has the distribution of a sample given its acceptance, so it is correct with probability <M x="p\beta/q"/> by Bayes&apos; rule. If all are rejected, the last one is correct
                    with probability <M x="p(1 - \beta)/(1 - q)"/>. The special cases follow by insertion and because <M x="(1 - q)^N \to 0"/>.
                </p>} ko={<p>
                    하나 이상을 받아들일 확률은 <M x="1 - (1 - q)^N"/>이다. 처음으로 받아들인 sample의 분포는 받아들였다는 조건에서의 sample 분포이므로, Bayes 정리에 의해 정답일 확률은 <M x="p\beta/q"/>이다. 모두 거부한 경우 마지막 sample이 정답일 확률은{" "}
                    <M x="p(1 - \beta)/(1 - q)"/>이다. 나머지는 값을 대입하고 <M x="(1 - q)^N \to 0"/>을 쓰면 얻는다.
                </p>}/>
            </Proof>
            <Example title={t("a weak model and two verifiers", "약한 모델과 두 verifier")}>
                <T en={<p>
                    Let <M x="p = 0.2"/>. With an exact verifier, 8 samples give <M x="1 - 0.8^8 = 0.832"/>, and the first correct sample is expected after <M x="1/p = 5"/> samples. A verifier with <M x="\beta = 0.9"/> and{" "}
                    <M x="\alpha = 0.1"/> has <M x="q = 0.26"/> and the limit <M x="0.18/0.26 = 0.692"/>. No number of samples exceeds this value. To reach 0.95, the verifier must accept fewer than about 1.2% of the wrong answers.
                </p>} ko={<p>
                    <M x="p = 0.2"/>라 하자. 정확한 verifier를 쓰면 sample 8개로 <M x="1 - 0.8^8 = 0.832"/>를 얻고, 첫 정답이 나올 때까지 필요한 sample 수의 기댓값은 <M x="1/p = 5"/>이다. <M x="\beta = 0.9"/>, <M x="\alpha = 0.1"/>인 verifier는{" "}
                    <M x="q = 0.26"/>이고 극한값은 <M x="0.18/0.26 = 0.692"/>이다. Sample을 아무리 늘려도 이 값을 넘지 못한다. 0.95에 도달하려면 verifier가 받아들이는 오답이 약 1.2%보다 적어야 한다.
                </p>}/>
            </Example>
            <T en={<p>
                Over a set of problems, <M x="p"/> varies. Since <M x="1 - (1 - p)^N"/> is concave in <M x="p"/>, Jensen&apos;s inequality gives <M x="\mathbb{E}[1 - (1 - p)^N] \le 1 - (1 - \mathbb{E}[p])^N"/>. The average accuracy of a benchmark therefore
                overestimates the benefit of sampling. Problems with <M x="p = 0"/> are never solved. Brown et al. (2024) measured this share of solved problems as a function of the number of samples, and call it coverage.
            </p>} ko={<p>
                여러 문제로 이루어진 set에서는 <M x="p"/>가 문제마다 다르다. <M x="1 - (1 - p)^N"/>은 <M x="p"/>에 대해 concave이므로 Jensen 부등식에 의해 <M x="\mathbb{E}[1 - (1 - p)^N] \le 1 - (1 - \mathbb{E}[p])^N"/>이다. 따라서 benchmark의 평균 정확도로 계산하면
                sampling의 효과를 실제보다 크게 예측한다. <M x="p = 0"/>인 문제는 결코 풀리지 않는다. Brown et al.(2024)은 정답이 하나라도 나온 문제의 비율을 sample 수의 함수로 측정하고 이를 coverage라고 불렀다.
            </p>}/>

            <h2>{t("Majority Voting", "Majority vote")}</h2>
            <T en={<p>
                Without a verifier the samples can vote. Self-consistency (Wang et al., 2022) samples <M x="N"/> reasoning paths, discards the paths and returns the most frequent answer. The share of an answer <M x="y"/> among the samples estimates{" "}
                <M x="\sum_z p_\theta(z, y \mid x)"/>, so the vote approximates the most probable answer after summing over all paths. A single greedy decoding follows only one path.
            </p>} ko={<p>
                Verifier가 없으면 sample끼리 투표할 수 있다. Self-consistency(Wang et al., 2022)는 reasoning path <M x="N"/>개를 뽑고, path는 버리고 가장 많이 나온 답을 고른다. Sample에서 답 <M x="y"/>의 비율은{" "}
                <M x="\sum_z p_\theta(z, y \mid x)"/>의 추정값이므로, 투표는 모든 path에 대해 합한 뒤 가장 확률이 높은 답을 근사한다. Greedy decoding은 path 하나만 따라간다.
            </p>}/>
            <Theorem title={t("the vote converges to the most probable answer", "투표는 가장 확률이 높은 답으로 수렴한다")}>
                <T en={<p>
                    Let the answers have the probabilities <M x="q_0, q_1, \dots, q_K"/>, and let <M x="q_0"/> be strictly the largest. The probability that answer 0 does not win the vote of <M x="N"/> independent samples is at most
                </p>} ko={<p>
                    답들의 확률이 <M x="q_0, q_1, \dots, q_K"/>이고 <M x="q_0"/>가 다른 모든 값보다 크다고 하자. 독립적인 sample <M x="N"/>개의 투표에서 답 0이 뽑히지 않을 확률은 다음 값 이하이다.
                </p>}/>
                <Equation x="\sum_{j=1}^{K} \exp\!\Big( -\tfrac12 N (q_0 - q_j)^2 \Big)" terms={[
                    ["q_j", t("probability that one sample has answer j", "sample 하나의 답이 j일 확률")],
                    ["K", t("number of other answers", "나머지 답의 수")],
                    ["N", t("number of samples", "sample의 수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    If answer 0 does not win, some answer <M x="j"/> has at least as many votes. For fixed <M x="j"/> let <M x="D_i"/> be 1 if sample <M x="i"/> has answer 0, <M x="-1"/> if it has answer <M x="j"/>, and 0 otherwise. The <M x="D_i"/> are
                    independent, lie in an interval of length 2 and have the mean <M x="q_0 - q_j"/>. Hoeffding&apos;s inequality bounds the probability of <M x="\sum_i D_i \le 0"/> by{" "}
                    <M x="\exp(-2N^2(q_0 - q_j)^2 / (4N))"/>. The sum over <M x="j"/> bounds the probability that any of these events occurs.
                </p>} ko={<p>
                    답 0이 뽑히지 않으면 표를 같거나 더 많이 얻은 답 <M x="j"/>가 있다. <M x="j"/>를 고정하고, sample <M x="i"/>의 답이 0이면 <M x="D_i = 1"/>, <M x="j"/>이면 <M x="D_i = -1"/>, 그 밖이면 <M x="D_i = 0"/>이라 하자. <M x="D_i"/>는 서로 독립이고 길이가 2인
                    구간 안에 있으며 평균은 <M x="q_0 - q_j"/>이다. Hoeffding 부등식에 의해 <M x="\sum_i D_i \le 0"/>일 확률은 <M x="\exp(-2N^2(q_0 - q_j)^2 / (4N))"/> 이하이다. 이 사건들 가운데 하나라도 일어날 확률은 <M x="j"/>에 대한 합 이하이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The vote thus finds the mode of the answer distribution. If the correct answer is the mode, its probability may be far below <M x="1/2"/>. If a wrong answer is the mode, more samples make the result worse. For only two answers and
                odd <M x="N"/>, the probability of a correct vote is
            </p>} ko={<p>
                즉 투표는 답 분포의 mode를 찾는다. 정답이 mode이면 그 확률이 <M x="1/2"/>보다 훨씬 작아도 된다. 오답이 mode이면 sample을 늘릴수록 결과가 나빠진다. 답이 두 가지뿐이고 <M x="N"/>이 홀수이면 투표 결과가 정답일 확률은 다음과 같다.
            </p>}/>
            <Equation x="P_{\text{maj}} = \sum_{k = (N+1)/2}^{N} \binom{N}{k} p^k (1 - p)^{N - k}" terms={[
                ["P_{\\text{maj}}", t("probability that more than half of the samples are correct", "sample의 절반보다 많은 수가 정답일 확률")],
                ["k", t("number of correct samples", "정답인 sample의 수")],
                ["p", t("probability that one sample is correct", "sample 하나가 정답일 확률")],
            ]}/>
            <T en={<p>
                For <M x="p = 0.6"/> and three samples this is <M x="3 \cdot 0.36 \cdot 0.4 + 0.216 = 0.648"/>, and for <M x="p = 0.4"/> it is <M x="0.352"/>. In the same situation an exact verifier reaches <M x="1 - 0.4^3 = 0.936"/> and{" "}
                <M x="1 - 0.6^3 = 0.784"/>.
            </p>} ko={<p>
                <M x="p = 0.6"/>이고 sample이 세 개이면 <M x="3 \cdot 0.36 \cdot 0.4 + 0.216 = 0.648"/>이고, <M x="p = 0.4"/>이면 <M x="0.352"/>이다. 같은 조건에서 정확한 verifier를 쓰면 각각 <M x="1 - 0.4^3 = 0.936"/>,{" "}
                <M x="1 - 0.6^3 = 0.784"/>이다.
            </p>}/>
            <SamplingChart/>
            <table>
                <caption>{t("Table 2. Accuracy of the answer-only model with N samples", "표 2. 답만 출력하는 모델에서 sample이 N개일 때의 정확도")}</caption>
                <thead><tr><th>N</th><th>1</th><th>3</th><th>5</th><th>9</th><th>17</th><th>33</th><th>65</th></tr></thead>
                <tbody>
                    <tr><th>{t("majority vote", "majority vote")}</th><td>0.800</td><td>0.867</td><td>0.883</td><td>0.897</td><td>0.893</td><td>0.903</td><td>0.910</td></tr>
                    <tr><th>{t("exact verifier", "정확한 verifier")}</th><td>0.800</td><td>0.953</td><td>0.960</td><td>0.983</td><td>0.993</td><td>0.993</td><td>0.993</td></tr>
                    <tr><th><M x="\mathbb{E}[1 - (1 - p)^N]"/></th><td>0.805</td><td>0.941</td><td>0.964</td><td>0.978</td><td>0.987</td><td>0.991</td><td>0.993</td></tr>
                    <tr><th><M x="1 - (1 - \mathbb{E}[p])^N"/></th><td>0.805</td><td>0.993</td><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "One block, 300 problems, temperature 1, 128 samples per problem. For each N, N of these samples are chosen at random without replacement. The probability p of each problem is estimated from its 128 samples.",
                "Block 1개, 문제 300개, temperature 1, 문제마다 sample 128개. N마다 이 가운데 N개를 비복원으로 무작위로 골랐다. 문제별 확률 p는 sample 128개로 추정했다.")}</p>
            <T en={<p>
                The vote approaches the share of problems for which the correct answer is the mode. It ends near 0.91, close to the accuracy of greedy decoding on the 2,000 problems of Table 1. For 10% of the problems, <M x="p"/> is below <M x="1/2"/>. The exact verifier
                needs only one correct sample and reaches 0.993. The remaining 0.7% are 2 problems for which none of the 128 samples was correct. The third row agrees with the measurement, whereas the last row, computed from the average <M x="p"/>, is far too
                optimistic, as Jensen&apos;s inequality predicts. For the scratchpad model at temperature 1.5 the mean of <M x="p"/> is 0.968, and three samples were sufficient for all 300 problems with both methods.
            </p>} ko={<p>
                투표의 정확도는 정답이 mode인 문제의 비율에 가까워진다. 최종값은 약 0.91이고 표 1의 문제 2,000개에 대한 greedy decoding의 정확도와 비슷하다. 전체 문제의 10%에서는 <M x="p"/>가 <M x="1/2"/>보다 작다. 정확한 verifier는 정답인 sample이 하나만 있으면
                되므로 0.993에 도달한다. 나머지 0.7%는 sample 128개 중 정답이 하나도 없었던 문제 2개이다. 셋째 행은 측정값과 일치하지만, 평균 <M x="p"/>로 계산한 마지막 행은 Jensen 부등식이 말하는 대로 실제보다 훨씬 높다. Scratchpad 모델은 temperature 1.5에서 <M x="p"/>의 평균이
                0.968이고, 두 방법 모두 sample 세 개로 문제 300개를 전부 맞혔다.
            </p>}/>

            <h2>{t("Checking Steps and Search", "단계의 검증과 search")}</h2>
            <T en={<p>
                A verifier can judge the final answer or every step. Lightman et al. (2023) call the corresponding training signals outcome supervision and process supervision. The difference in cost grows with the length of the solution.
            </p>} ko={<p>
                Verifier는 마지막 답만 판정할 수도 있고 단계마다 판정할 수도 있다. Lightman et al.(2023)은 각각에 해당하는 학습 신호를 outcome supervision과 process supervision이라고 부른다. 풀이가 길수록 두 방식의 비용 차이가 커진다.
            </p>}/>
            <Theorem title={t("cost of a correct chain", "올바른 풀이를 얻는 비용")}>
                <T en={<p>
                    A solution has <M x="n"/> steps, and each step is correct with probability <M x="s"/>, independently. The expected number of generated steps until a correct solution is found is <M x="n / s^n"/> if only complete solutions are checked, and{" "}
                    <M x="n / s"/> if every step is checked and repeated until it is correct.
                </p>} ko={<p>
                    풀이는 <M x="n"/>단계이고 각 단계는 독립적으로 확률 <M x="s"/>로 올바르다고 하자. 올바른 풀이를 찾을 때까지 생성하는 단계 수의 기댓값은, 완성된 풀이만 검사하면 <M x="n / s^n"/>이고, 단계마다 검사하여 맞을 때까지 다시 생성하면 <M x="n / s"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    A complete solution is correct with probability <M x="s^n"/>. The number of attempts has a geometric distribution with mean <M x="1/s^n"/>, and each attempt has <M x="n"/> steps. In the second case each of the <M x="n"/> steps requires{" "}
                    <M x="1/s"/> attempts on average.
                </p>} ko={<p>
                    완성된 풀이가 올바를 확률은 <M x="s^n"/>이다. 시도 횟수는 평균이 <M x="1/s^n"/>인 기하분포를 따르고 시도마다 <M x="n"/>단계를 생성한다. 둘째 경우에는 <M x="n"/>개의 단계마다 평균 <M x="1/s"/>번 시도한다.
                </p>}/>
            </Proof>
            <T en={<p>
                For <M x="s = 0.9"/> and <M x="n = 20"/> the values are <M x="164.5"/> and <M x="22.2"/> steps. The second strategy is a search in a tree whose nodes are partial solutions. Tree of thoughts (Yao et al., 2023) lets a language model propose several next steps, lets it
                also rate the partial solutions, and explores the tree by breadth-first or depth-first search. The rating is an imperfect verifier, so the limit derived above applies to every step. If a verifier wrongly rejects correct steps or cannot recognize an
                error until later, the search must return to earlier nodes.
            </p>} ko={<p>
                <M x="s = 0.9"/>, <M x="n = 20"/>이면 두 값은 각각 <M x="164.5"/>단계와 <M x="22.2"/>단계이다. 둘째 방법은 부분 풀이를 node로 하는 tree에서의 search이다. Tree of thoughts(Yao et al., 2023)는 language model이 다음 단계를 여러 개 제안하고 부분 풀이도 스스로 평가하게 하며,
                breadth-first search나 depth-first search로 tree를 탐색한다. 이 평가는 불완전한 verifier이므로 위에서 유도한 한계가 단계마다 적용된다. Verifier가 올바른 단계를 잘못 거부하거나 오류를 나중에야 알아낼 수 있으면 앞의 node로 되돌아가야 한다.
            </p>}/>

            <h2>{t("Longer Reasoning by Training", "학습으로 얻는 긴 reasoning")}</h2>
            <T en={<p>
                The samples accepted by a verifier can also be used for training. If the reward is 1 for a correct final answer and 0 otherwise, reinforcement learning increases the probability <M x="p"/> of a single sample, instead of repeating the sampling
                for each question. DeepSeek-AI (2025) trained a large model in this way with group relative policy optimization and reported that the length of its reasoning increased during the training. The <a href={`${RL}/grpo${query}`}>GRPO</a> page of
                the reinforcement learning notes derives the algorithm. The length can also be controlled at inference. Muennighoff et al. (2025) end the reasoning at a token limit or append the word &ldquo;Wait&rdquo; when the model wants to stop. Snell et
                al. (2024) compare the use of a fixed budget for more samples, for revisions of an answer and for a larger model, and find that the best choice depends on the difficulty of the question.
            </p>} ko={<p>
                Verifier가 받아들인 sample을 학습에 쓸 수도 있다. 마지막 답이 맞으면 1, 틀리면 0인 reward를 쓰면 강화학습이 sample 하나가 정답일 확률 <M x="p"/>를 높이므로, 질문마다 여러 번 sampling하지 않아도 된다. DeepSeek-AI(2025)는 GRPO(group relative policy
                optimization)로 큰 모델을 이렇게 학습했고, 학습하는 동안 reasoning의 길이가 늘어났다고 보고했다. 알고리즘은 강화학습 노트의 <a href={`${RL}/grpo${query}`}>GRPO</a> 페이지에서 유도한다. Reasoning의 길이는 inference에서도 조절할 수 있다. Muennighoff et al.(2025)은
                token 수의 상한에서 reasoning을 끝내거나, 모델이 끝내려 할 때 &ldquo;Wait&rdquo;라는 단어를 덧붙인다. Snell et al.(2024)은 정해진 계산량을 더 많은 sample, 답의 수정, 더 큰 모델에 쓰는 경우를 비교했고, 최선의 선택이 질문의 난이도에 따라 달라짐을 보였다.
            </p>}/>

            <Algorithm code={`def answer(x, N, verifier = none):
    samples ← []
    repeat N times, in parallel:
        z ~ p(z | x) with temperature τ                  # 1
        y ~ p(y | x, z)
        samples.append((z, y))
    if verifier is given:
        for (z, y) in samples:
            if verifier(x, z, y) accepts: return y       # 2
        return y of the last sample
    votes ← count of each distinct y in samples          # 3
    return argmax_y votes[y]                             # 4`} steps={[
                {en: <>At temperature 0 all samples are equal and nothing is gained. A higher temperature increases the variety of the paths and lowers the probability that each step is correct.</>,
                    ko: <>Temperature가 0이면 모든 sample이 같으므로 이득이 없다. Temperature를 높이면 path가 다양해지지만 각 단계가 맞을 확률은 낮아진다.</>},
                {en: <>If the verifier returns a score instead of a decision, the sample with the highest score is chosen. Samples can also be drawn one at a time until one is accepted, which needs <M x="1/q"/> samples on average.</>,
                    ko: <>Verifier가 판정이 아니라 score를 출력하면 score가 가장 높은 sample을 고른다. 하나를 받아들일 때까지 차례로 뽑아도 되며, 이때 필요한 sample은 평균 <M x="1/q"/>개이다.</>},
                {en: <>Answers must be brought to a common form before counting, for example 65605 and 065605. Unreadable answers do not vote.</>,
                    ko: <>세기 전에 답을 같은 형식으로 바꾸어야 한다. 예를 들어 65605와 065605는 같은 답이다. 읽을 수 없는 답은 투표에서 제외한다.</>},
                {en: <>The cost is <M x="N"/> times the tokens of one solution. The samples can run in parallel, whereas the tokens of one chain of thought must be generated in sequence.</>,
                    ko: <>비용은 풀이 하나의 token 수의 <M x="N"/>배이다. Sample은 병렬로 뽑을 수 있지만 chain of thought 하나의 token은 차례로 생성해야 한다.</>},
            ]}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Independence.</strong> The formulas hold for independent samples of one problem. Errors that the model makes on every attempt, for example because of a missing fact, are not removed by a vote.</li>
                <li><strong>Quality of the verifier.</strong> A trained verifier has errors that are not random. With many samples, the selection searches for answers that the verifier accepts wrongly, and the accuracy can decrease, as Cobbe et al. (2021) observed.</li>
                <li><strong>Answers that cannot be compared.</strong> A vote requires a short answer in a common form. For an essay or a robot trajectory, two correct answers are rarely identical.</li>
                <li><strong>Written steps are not an explanation.</strong> The steps increase the accuracy, but they need not describe the computation that determined the answer.</li>
                <li><strong>Scope of the measurements.</strong> The model was trained on the exact format of one task with 5 digits. It cannot process longer numbers, and the results do not transfer to the reasoning of large models. Statements about these are cited from the
                    papers below.</li>
            </ul>} ko={<ul>
                <li><strong>독립성.</strong> 위의 식은 한 문제에 대한 독립적인 sample에서 성립한다. 필요한 지식이 없는 경우처럼 모델이 매번 같은 오류를 내면 투표로 없앨 수 없다.</li>
                <li><strong>Verifier의 품질.</strong> 학습한 verifier의 오류는 무작위가 아니다. Sample이 많아지면 verifier가 잘못 받아들이는 답을 찾아내게 되어 정확도가 낮아질 수도 있으며, Cobbe et al.(2021)이 이를 관찰했다.</li>
                <li><strong>비교할 수 없는 답.</strong> 투표를 하려면 답이 짧고 형식이 같아야 한다. 긴 글이나 로봇 trajectory에서는 올바른 답 두 개가 일치하는 경우가 드물다.</li>
                <li><strong>설명이 아닌 중간 단계.</strong> 중간 단계는 정확도를 높이지만, 답을 결정한 계산을 그대로 나타낸다는 보장은 없다.</li>
                <li><strong>측정의 범위.</strong> 이 모델은 5자리 덧셈 하나의 정해진 형식으로 학습했다. 더 긴 수는 처리할 수 없고, 측정 결과를 큰 모델의 reasoning에 적용할 수 없다. 큰 모델에 대한 내용은 아래의 논문을 인용한 것이다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/language/reasoning.py", code: python}, {path: "python/ai/language/train_reasoning.py", code: training},
                {path: "document/src/engine/reasoning.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>M. Nye, A. J. Andreassen, G. Gur-Ari, H. Michalewski, J. Austin, et al., <a href="https://arxiv.org/abs/2112.00114">Show Your Work: Scratchpads for Intermediate Computation with Language Models</a>, 2021.</li>
                <li>K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, et al., <a href="https://arxiv.org/abs/2110.14168">Training Verifiers to Solve Math Word Problems</a>, 2021.</li>
                <li>J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, et al., <a href="https://arxiv.org/abs/2201.11903">Chain-of-Thought Prompting Elicits Reasoning in Large Language Models</a>, NeurIPS, 2022.</li>
                <li>X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, et al., <a href="https://arxiv.org/abs/2203.11171">Self-Consistency Improves Chain of Thought Reasoning in Language Models</a>, 2022.</li>
                <li>T. Kojima, S. S. Gu, M. Reid, Y. Matsuo, Y. Iwasawa, <a href="https://arxiv.org/abs/2205.11916">Large Language Models are Zero-Shot Reasoners</a>, NeurIPS, 2022.</li>
                <li>M. Turpin, J. Michael, E. Perez, S. R. Bowman, <a href="https://arxiv.org/abs/2305.04388">Language Models Don&apos;t Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting</a>, NeurIPS, 2023.</li>
                <li>S. Yao, D. Yu, J. Zhao, I. Shafran, T. L. Griffiths, et al., <a href="https://arxiv.org/abs/2305.10601">Tree of Thoughts: Deliberate Problem Solving with Large Language Models</a>, NeurIPS, 2023.</li>
                <li>G. Feng, B. Zhang, Y. Gu, H. Ye, D. He, L. Wang, <a href="https://arxiv.org/abs/2305.15408">Towards Revealing the Mystery behind Chain of Thought: A Theoretical Perspective</a>, NeurIPS, 2023.</li>
                <li>H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, B. Baker, et al., <a href="https://arxiv.org/abs/2305.20050">Let&apos;s Verify Step by Step</a>, 2023.</li>
                <li>W. Merrill, A. Sabharwal, <a href="https://arxiv.org/abs/2310.07923">The Expressive Power of Transformers with Chain of Thought</a>, 2023.</li>
                <li>Z. Li, H. Liu, D. Zhou, T. Ma, <a href="https://arxiv.org/abs/2402.12875">Chain of Thought Empowers Transformers to Solve Inherently Serial Problems</a>, 2024.</li>
                <li>B. Brown, J. Juravsky, R. Ehrlich, R. Clark, Q. V. Le, et al., <a href="https://arxiv.org/abs/2407.21787">Large Language Monkeys: Scaling Inference Compute with Repeated Sampling</a>, 2024.</li>
                <li>C. Snell, J. Lee, K. Xu, A. Kumar, <a href="https://arxiv.org/abs/2408.03314">Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters</a>, 2024.</li>
                <li>DeepSeek-AI, <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a>, 2025.</li>
                <li>N. Muennighoff, Z. Yang, W. Shi, X. L. Li, L. Fei-Fei, et al., <a href="https://arxiv.org/abs/2501.19393">s1: Simple test-time scaling</a>, 2025.</li>
            </ul>
        </>
    )
}

export default Reasoning
