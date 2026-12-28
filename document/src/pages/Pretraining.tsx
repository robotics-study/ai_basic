import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import PretrainingLab from "../views/PretrainingLab"
import python from "../../../python/ai/attention/pretraining.py?raw"
import training from "../../../python/ai/attention/train_pretraining.py?raw"
import typescript from "../engine/pretraining.ts?raw"

const Pretraining = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Pretraining fits a transformer to text without labels, and fine-tuning adapts the weights to a task with few labels. BERT, GPT and T5 use nearly the same block and differ in the prediction problem that
                they solve during pretraining. This page formulates the three objectives, derives what each of them estimates, and compares three small models that were trained on the same text.
            </p>} ko={<p>
                Pretraining은 label이 없는 글로 transformer를 학습하고, fine-tuning은 그 weight를 label이 적은 task에 맞춘다. BERT, GPT, T5의 block은 거의 같고, pretraining에서 푸는 예측 문제가 다르다. 이 페이지에서는 세
                목적함수를 정식화하고 각각이 무엇을 추정하는지 유도한 뒤, 같은 글로 학습한 작은 모델 세 개를 비교한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Let <M x="x = (x_1, \dots, x_T)"/> be a text from an unknown distribution <M x="p"/>. A pretraining objective derives an input <M x="\tilde x"/> and targets from the text itself. It is specified by three choices: the input, the
                set <M x="S"/> of positions with a target, and the pairs of positions between which attention is allowed. The loss is the mean cross-entropy over the targets:
            </p>} ko={<p>
                <M x="x = (x_1, \dots, x_T)"/>를 알려지지 않은 분포 <M x="p"/>에서 나온 글이라 하자. Pretraining 목적함수는 글 자체에서 입력 <M x="\tilde x"/>와 target을 만든다. 정해야 할 것은 입력, target이 있는 위치의 집합{" "}
                <M x="S"/>, attention을 허용하는 위치의 쌍이다. Loss는 target에 대한 cross-entropy의 평균이다.
            </p>}/>
            <Equation x="\mathcal{L}(\theta) = \mathbb{E}\Big[ -\frac{1}{|S|} \sum_{i \in S} \log p_\theta(y_i \mid \tilde x, i) \Big], \qquad a_{ij} = 0 \;\text{ if }\; (i, j) \notin \mathcal{A}" terms={[
                ["\\tilde x", t("new term: input derived from the text", "새로 추가된 항. 글에서 만든 입력")],
                ["y_i", t("target at position i", "위치 i의 target")],
                ["S", t("new term: set of positions with a target", "새로 추가된 항. Target이 있는 위치의 집합")],
                ["a_{ij}", t("attention weight with which position i reads position j", "위치 i가 위치 j를 읽는 attention weight")],
                ["\\mathcal{A}", t("new term: allowed pairs, the attention mask", "새로 추가된 항. 허용된 쌍. Attention mask")],
            ]}/>
            <table>
                <caption>{t("Table 1. Three pretraining objectives", "표 1. 세 가지 pretraining 목적함수")}</caption>
                <thead><tr><th/><th>masked</th><th>causal</th><th>span corruption</th></tr></thead>
                <tbody>
                    <tr><th>{t("input", "입력")}</th><td>{t("text with 15% of the words hidden", "단어의 15%를 가린 글")}</td><td>{t("text", "글")}</td><td>{t("text with spans replaced by sentinels, then the spans", "span을 sentinel로 바꾼 글과, 그 뒤에 이어진 span")}</td></tr>
                    <tr><th>{t("targets", "target")}</th><td>{t("the hidden words", "가린 단어")}</td><td>{t("the next word at every position", "모든 위치에서 다음 단어")}</td><td>{t("the removed spans, word by word", "제거한 span의 단어를 차례로")}</td></tr>
                    <tr><th>{t("position i may read j", "위치 i가 j를 읽는 조건")}</th><td>{t("always", "항상")}</td><td><M x="j \le i"/></td><td><T en={<><M x="j \le i"/> or <M x="j"/> in the input</>} ko={<><M x="j \le i"/>이거나 <M x="j"/>가 입력에 속함</>}/></td></tr>
                    <tr><th>{t("model", "모델")}</th><td>BERT (Devlin et al., 2018)</td><td>GPT (Radford et al., 2018)</td><td>T5 (Raffel et al., 2020)</td></tr>
                    <tr><th>{t("stack", "구조")}</th><td>encoder-only</td><td>decoder-only</td><td>encoder-decoder</td></tr>
                </tbody>
            </table>

            <h2>{t("Masked Language Modeling", "Masked language modeling")}</h2>
            <T en={<p>
                If every position could read the text without a mask and without any hidden word, the word at position <M x="i"/> could be copied. BERT therefore changes the input. Each position is chosen with probability 0.15. A chosen word is
                replaced by the token &lt;mask&gt; with probability 0.8 and by a random word with probability 0.1, and it remains unchanged with probability 0.1. The last two cases occur because the token &lt;mask&gt; does not appear during fine-tuning, and
                the states of ordinary words must also be useful. To see what the objective estimates, consider the case in which one word is hidden.
            </p>} ko={<p>
                모든 위치가 mask 없이, 가린 단어도 없이 글을 읽을 수 있다면 위치 <M x="i"/>의 단어를 그대로 복사할 수 있다. 그래서 BERT는 입력을 바꾼다. 각 위치를 확률 0.15로 고르고, 고른 단어를 확률 0.8로 &lt;mask&gt; token, 확률 0.1로 무작위 단어로
                바꾸며, 확률 0.1로 그대로 둔다. 뒤의 두 경우를 두는 이유는 fine-tuning에는 &lt;mask&gt;가 나오지 않으므로 일반 단어의 state도 유용해야 하기 때문이다. 이 목적함수가 무엇을 추정하는지 보기 위해 단어 하나를 가리는 경우를 생각하자.
            </p>}/>
            <Theorem title={t("masked prediction estimates the conditionals", "masked prediction은 조건부 분포를 추정한다")}>
                <T en={<p>
                    Let one position <M x="i"/> be hidden, chosen uniformly, and let <M x="x_{-i}"/> be the other words. Then
                </p>} ko={<p>
                    균등하게 고른 위치 <M x="i"/> 하나를 가리고, 나머지 단어를 <M x="x_{-i}"/>라 하자. 그러면 다음이 성립한다.
                </p>}/>
                <Equation x="\mathcal{L}_{\text{mask}} = \frac1T \sum_{i=1}^{T} \Big( H(X_i \mid X_{-i}) + \mathbb{E}_{x_{-i}}\big[ \operatorname{KL}\big( p(\cdot \mid x_{-i}) \,\|\, p_\theta(\cdot \mid x_{-i}) \big) \big] \Big)" terms={[
                    ["x_{-i}", t("all words except the one at position i", "위치 i를 뺀 모든 단어")],
                    ["H(X_i \\mid X_{-i})", t("conditional entropy of the text distribution, independent of the model", "글 분포의 조건부 entropy. 모델과 무관하다")],
                    ["p_\\theta(\\cdot \\mid x_{-i})", t("prediction of the model for the hidden word", "가린 단어에 대한 모델의 예측")],
                ]}/>
                <T en={<p>The minimum is attained exactly by the conditional distributions of the text, <M x="p_\theta(\cdot \mid x_{-i}) = p(\cdot \mid x_{-i})"/>.</p>}
                   ko={<p>최솟값은 모델이 글의 조건부 분포와 같을 때, 즉 <M x="p_\theta(\cdot \mid x_{-i}) = p(\cdot \mid x_{-i})"/>일 때에만 얻는다.</p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Take the expectation first over <M x="x_i"/> with <M x="x_{-i}"/> fixed. The cross-entropy between <M x="p(\cdot \mid x_{-i})"/> and the prediction is the entropy of the former plus the divergence. The expectation over{" "}
                    <M x="x_{-i}"/> turns the entropy into the conditional entropy, and the average over <M x="i"/> gives the formula. The divergence is non-negative and 0 only for equal distributions.
                </p>} ko={<p>
                    먼저 <M x="x_{-i}"/>를 고정하고 <M x="x_i"/>에 대한 기댓값을 취한다. <M x="p(\cdot \mid x_{-i})"/>와 예측 사이의 cross-entropy는 앞 분포의 entropy와 divergence의 합이다. <M x="x_{-i}"/>에 대한 기댓값을 취하면
                    entropy는 조건부 entropy가 되고, <M x="i"/>에 대해 평균하면 위의 식을 얻는다. Divergence는 0 이상이며 두 분포가 같을 때만 0이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The sum <M x="\sum_i \log p_\theta(x_i \mid x_{-i})"/> is the logarithm of the pseudo-likelihood of Besag (1975). It is not the log-likelihood of the text. The relation between the conditionals and the joint distribution is given by a
                result of Brook (1964).
            </p>} ko={<p>
                합 <M x="\sum_i \log p_\theta(x_i \mid x_{-i})"/>는 Besag(1975)의 pseudo-likelihood에 로그를 취한 값이며, 글의 log-likelihood가 아니다. 조건부 분포와 결합 분포의 관계는 Brook(1964)의 결과로 나타난다.
            </p>}/>
            <Theorem title={t("the conditionals determine a positive distribution", "양의 분포는 조건부 분포로 정해진다")}>
                <T en={<p>If <M x="p(x) > 0"/> for all texts of length <M x="T"/>, then for any two texts <M x="x"/> and <M x="z"/></p>}
                   ko={<p>길이가 <M x="T"/>인 모든 글에서 <M x="p(x) > 0"/>이면, 임의의 두 글 <M x="x"/>와 <M x="z"/>에 대해 다음이 성립한다.</p>}/>
                <Equation x="\frac{p(x)}{p(z)} = \prod_{i=1}^{T} \frac{p(x_i \mid x_1, \dots, x_{i-1}, z_{i+1}, \dots, z_T)}{p(z_i \mid x_1, \dots, x_{i-1}, z_{i+1}, \dots, z_T)}" terms={[
                    ["x, z", t("two texts of the same length", "길이가 같은 두 글")],
                    ["p(x_i \\mid \\cdots)", t("conditional distribution of one word given all others", "나머지 모든 단어가 주어졌을 때 한 단어의 조건부 분포")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="s^{(i)} = (x_1, \dots, x_i, z_{i+1}, \dots, z_T)"/>, so <M x="s^{(0)} = z"/> and <M x="s^{(T)} = x"/>. The texts <M x="s^{(i)}"/> and <M x="s^{(i-1)}"/> differ only at position <M x="i"/>. Dividing both
                    probabilities by the probability of the other words shows that <M x="p(s^{(i)}) / p(s^{(i-1)})"/> is the factor <M x="i"/> of the product. The product of these ratios telescopes to <M x="p(x)/p(z)"/>.
                </p>} ko={<p>
                    <M x="s^{(i)} = (x_1, \dots, x_i, z_{i+1}, \dots, z_T)"/>라 하면 <M x="s^{(0)} = z"/>, <M x="s^{(T)} = x"/>이다. <M x="s^{(i)}"/>와 <M x="s^{(i-1)}"/>는 위치 <M x="i"/>에서만 다르다. 두 확률을 나머지 단어의
                    확률로 나누면 <M x="p(s^{(i)}) / p(s^{(i-1)})"/>가 곱의 <M x="i"/>번째 인자임을 알 수 있다. 이 비율을 모두 곱하면 중간 항이 소거되어 <M x="p(x)/p(z)"/>가 남는다.
                </p>}/>
            </Proof>
            <T en={<p>
                The exact conditionals of a positive distribution thus contain the same information as the distribution. Using them is difficult for three reasons. The product <M x="\prod_i p_\theta(x_i \mid x_{-i})"/> is not normalized. The
                conditionals of a trained network need not belong to any common joint distribution. And a text cannot be produced from left to right, because every conditional requires all other words. Wang &amp; Cho (2019) generate text with BERT by Gibbs
                sampling, that is, by replacing one word after another many times.
            </p>} ko={<p>
                따라서 양의 분포에서 정확한 조건부 분포는 결합 분포와 같은 정보를 담고 있다. 그러나 이를 이용하는 데에는 세 가지 어려움이 있다. 곱 <M x="\prod_i p_\theta(x_i \mid x_{-i})"/>는 normalize되어 있지 않다. 학습한 신경망의 조건부 분포들이
                하나의 결합 분포에서 나온 것이라는 보장도 없다. 또 모든 조건부 분포에 나머지 단어 전체가 필요하므로 글을 왼쪽에서 오른쪽으로 생성할 수 없다. Wang &amp; Cho(2019)는 단어를 하나씩 바꾸는 일을 여러 번 반복하는 Gibbs sampling으로 BERT에서 글을
                생성한다.
            </p>}/>
            <Example title={t("two dependent words", "서로 의존하는 두 단어")}>
                <T en={<p>
                    Let the text consist of two words, <em>pick up</em> or <em>put down</em> with probability <M x="1/2"/> each. Given the second word, the first is certain, so both conditionals of each text are 1. The products of the conditionals are 1 for both
                    texts and have the sum 2, although the probabilities are <M x="1/2"/>. The conditionals would be the same if <em>pick up</em> had the probability 0.9. The theorem does not apply, because <em>pick down</em> has the probability 0. If both words are
                    hidden, the best predictions are <M x="1/2"/> for each word at each position. Drawing the two words independently then yields <em>pick down</em> or <em>put up</em> with probability <M x="1/2"/>.
                </p>} ko={<p>
                    글이 두 단어로 이루어지고 <em>pick up</em>과 <em>put down</em>의 확률이 각각 <M x="1/2"/>이라 하자. 둘째 단어가 주어지면 첫째 단어가 정해지므로 두 글의 조건부 확률은 모두 1이다. 조건부 확률의 곱은 두 글에서 모두 1이고 합은 2이지만, 실제 확률은{" "}
                    <M x="1/2"/>이다. <em>pick up</em>의 확률이 0.9여도 조건부 분포는 같다. <em>pick down</em>의 확률이 0이므로 위 정리는 적용되지 않는다. 두 단어를 모두 가리면 최적의 예측은 위치마다 두 단어에 <M x="1/2"/>씩이다. 이때 두 단어를
                    독립적으로 뽑으면 확률 <M x="1/2"/>로 <em>pick down</em>이나 <em>put up</em>이 나온다.
                </p>}/>
            </Example>

            <h2>{t("Causal Language Modeling", "Causal language modeling")}</h2>
            <T en={<p>
                GPT predicts the next word at every position and allows attention only to earlier positions. The product rule makes the sum of these losses the exact negative log-likelihood of the text, which the page <PageLink slug="llm"/> analyzes. The
                contrast with the masked objective follows from one property.
            </p>} ko={<p>
                GPT는 모든 위치에서 다음 단어를 예측하며, 앞선 위치에만 attention을 허용한다. 확률의 곱셈 정리에 의해 이 loss의 합은 글의 정확한 negative log-likelihood이며, 자세한 분석은 <PageLink slug="llm"/> 페이지에 있다. Masked 목적함수와의 차이는
                다음 성질에서 나온다.
            </p>}/>
            <Theorem title={t("causal conditionals always define a distribution", "causal 조건부 분포는 항상 하나의 분포를 정의한다")}>
                <T en={<p>
                    For arbitrary distributions <M x="p_\theta(\cdot \mid x_{<t})"/>, the product <M x="p_\theta(x) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})"/> has the sum 1 over all texts of length <M x="T"/>. Drawing{" "}
                    <M x="x_1, x_2, \dots, x_T"/> in this order from the conditionals gives an exact sample of <M x="p_\theta"/>.
                </p>} ko={<p>
                    임의의 분포 <M x="p_\theta(\cdot \mid x_{<t})"/>들에 대해, 길이가 <M x="T"/>인 모든 글에 대한 <M x="p_\theta(x) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})"/>의 합은 1이다. 조건부 분포에서{" "}
                    <M x="x_1, x_2, \dots, x_T"/>를 이 순서로 추출하면 <M x="p_\theta"/>의 정확한 sample을 얻는다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Only the last factor contains <M x="x_T"/>, and its sum over <M x="x_T"/> is 1. The remaining product has the same form with length <M x="T - 1"/>, so the claim follows by induction. The probability of drawing a text in this order is the product of
                    the probabilities of its steps, which is <M x="p_\theta(x)"/>.
                </p>} ko={<p>
                    <M x="x_T"/>는 마지막 인자에만 있고, <M x="x_T"/>에 대한 그 합은 1이다. 남은 곱은 길이가 <M x="T - 1"/>인 같은 형태이므로 귀납법으로 결론을 얻는다. 이 순서로 어떤 글을 뽑을 확률은 각 단계의 확률의 곱이고, 이는{" "}
                    <M x="p_\theta(x)"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                A causal model therefore generates text with one evaluation per word, and it assigns a probability to every text. It can also fill a blank between a left part <M x="l"/> and a right part <M x="r"/>, but only indirectly by Bayes&apos; rule:
            </p>} ko={<p>
                따라서 causal 모델은 단어마다 한 번의 계산으로 글을 생성하며, 모든 글에 확률을 부여한다. 왼쪽 부분 <M x="l"/>과 오른쪽 부분 <M x="r"/> 사이의 빈칸도 채울 수 있지만, Bayes 정리를 통해 간접적으로만 가능하다.
            </p>}/>
            <Equation x="p_\theta(w \mid l, r) = \frac{p_\theta(l, w, r)}{\sum_{w'} p_\theta(l, w', r)}" terms={[
                ["l, r", t("words on the left and on the right of the blank", "빈칸의 왼쪽과 오른쪽 단어들")],
                ["w", t("candidate for the blank", "빈칸에 넣을 후보")],
                ["w'", t("index over all words of the vocabulary", "vocabulary의 모든 단어에 대한 index")],
            ]}/>
            <T en={<p>
                The sum needs one evaluation of the text for every word of the vocabulary. The prediction <M x="p_\theta(w \mid l)"/> at the blank itself ignores <M x="r"/>. A masked model reads both sides in a single evaluation.
            </p>} ko={<p>
                분모를 구하려면 vocabulary의 단어마다 글 전체를 한 번씩 계산해야 한다. 빈칸 위치에서의 예측 <M x="p_\theta(w \mid l)"/>은 <M x="r"/>을 무시한다. Masked 모델은 한 번의 계산으로 양쪽을 모두 읽는다.
            </p>}/>

            <h2>Span Corruption</h2>
            <T en={<p>
                T5 combines both properties. Contiguous spans are removed from the text, and each is replaced by a different sentinel token. The output consists of the sentinels, each followed by the words of its span, and one final sentinel. The encoder
                reads the corrupted text without a mask, and the decoder writes the output from left to right.
            </p>} ko={<p>
                T5는 두 성질을 결합한다. 글에서 연속된 span들을 제거하고 각각을 서로 다른 sentinel token으로 바꾼다. 출력은 sentinel과 그 span의 단어를 차례로 적은 것이며, 마지막에 sentinel 하나를 더 둔다. Encoder는 바뀐 글을 mask 없이 읽고, decoder는 출력을 왼쪽에서
                오른쪽으로 쓴다.
            </p>}/>
            <Example title={t("two spans", "span 두 개")}>
                <p><code>the robot picks the red cube from the table</code></p>
                <T en={<p>
                    The spans <em>picks the</em> and <em>table</em> are removed. The input is <code>the robot &lt;1&gt; red cube from the &lt;2&gt;</code> and the output is <code>&lt;1&gt; picks the &lt;2&gt; table &lt;3&gt;</code>. Given the first output token, the loss
                    has 5 targets: <em>picks</em>, <em>the</em>, &lt;2&gt;, <em>table</em> and &lt;3&gt;. The sentinel after a span tells the model where the span ends, so the number of missing words is part of the prediction. A masked model
                    receives one &lt;mask&gt; per word and thus knows this number.
                </p>} ko={<p>
                    <em>picks the</em>와 <em>table</em>을 제거한다. 입력은 <code>the robot &lt;1&gt; red cube from the &lt;2&gt;</code>, 출력은 <code>&lt;1&gt; picks the &lt;2&gt; table &lt;3&gt;</code>이다. 첫 출력 token이 주어지면 loss의 target은{" "}
                    <em>picks</em>, <em>the</em>, &lt;2&gt;, <em>table</em>, &lt;3&gt;의 5개이다. Span 다음의 sentinel이 span의 끝을 나타내므로 빠진 단어의 수도 예측의 일부이다. Masked 모델은 단어마다 &lt;mask&gt;를 하나씩 받으므로 이 수를 알고 있다.
                </p>}/>
            </Example>
            <T en={<p>
                Raffel et al. (2020) also examine a single stack with a mask in which the input is read without restriction and the output causally, called prefix LM. The span model of this page has this form, so that all three
                models have the same blocks and the same number of parameters. The objective is a conditional likelihood of the output given the input, and the theorem on causal conditionals applies to it.
            </p>} ko={<p>
                Raffel et al.(2020)은 입력은 제한 없이, 출력은 causal로 읽는 mask를 쓰는 단일 stack도 비교하며 이를 prefix LM이라고 부른다. 이 페이지의 span 모델은 이 형태이다. 세 모델의 block과 파라미터 수를 같게 하기 위해서이다. 목적함수는 입력이 주어졌을 때
                출력의 조건부 likelihood이고, causal 조건부 분포에 대한 정리가 그대로 적용된다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                Three transformers with 2 blocks, 4 heads, dimension 64 and 182,582 parameters were trained on the same short stories (Eldan &amp; Li, 2023). The vocabulary has 1,200 words and 6 special tokens. Each model was trained for 10,000 steps with 64
                windows of 8 to 64 words. The blank is given to each model in the form of its own objective.
            </p>} ko={<p>
                Block 2개, head 4개, 차원 64, 파라미터 182,582개인 transformer 세 개를 같은 짧은 이야기(Eldan &amp; Li, 2023)로 학습했다. Vocabulary는 단어 1,200개와 특수 token 6개이다. 각 모델은 길이가 8~64단어인 window 64개를 쓰는 step을 10,000번
                학습했다. 빈칸은 각 모델의 목적함수에 맞는 형태로 입력한다.
            </p>}/>
            <PretrainingLab/>
            <table>
                <caption>{t("Table 2. Held-out loss and prediction of one missing word", "표 2. 학습에 사용하지 않은 글의 loss와 빠진 단어 하나의 예측")}</caption>
                <thead><tr><th>{t("prediction", "예측 방법")}</th><th>{t("loss of its own objective", "자신의 목적함수의 loss")}</th><th>{t("accuracy", "정확도")}</th><th><M x="-\log p"/>{t(" of the missing word", ", 빠진 단어")}</th></tr></thead>
                <tbody>
                    <tr><th>masked, <M x="p(w \mid l, r)"/></th><td>2.27</td><td>0.556</td><td>2.00</td></tr>
                    <tr><th>causal, <M x="p(w \mid l)"/></th><td>2.44</td><td>0.416</td><td>2.55</td></tr>
                    <tr><th>causal, <M x="p(l, w, r)"/>{t(" normalized over w", "를 w에 대해 normalize")}</th><td>2.44</td><td>0.690</td><td>1.32</td></tr>
                    <tr><th>span corruption</th><td>2.96</td><td>0.330</td><td>3.17</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "Losses in nats per target on the last tenth of the text. Accuracy and -log p on 1,000 sentences of 6 to 20 words from the same part, each with one blank that is neither the first nor the last word. A prediction counts as correct if the most probable of the 1,200 words is the original one.",
                "Loss는 글의 마지막 10분의 1에서 target당 nat으로 측정했다. 정확도와 -log p는 같은 부분에서 뽑은 6~20단어의 문장 1,000개에서 측정했으며, 문장마다 첫 단어와 마지막 단어가 아닌 단어 하나를 비웠다. 1,200개 단어 중 확률이 가장 큰 것이 원래 단어이면 맞은 것으로 센다.")}</p>
            <T en={<p>
                Reading both sides raises the accuracy from 0.416 for the causal prediction after the left part to 0.556 for the masked model. The causal model reaches 0.690 if it scores the complete sentence with every word of the vocabulary, but this takes 1,200
                evaluations per blank instead of one. A plausible reason for its advantage is the number of targets, which in each step is about seven times as large as for the masked model. The span model has the lowest accuracy. In training it sees few targets as
                well, and it also has to predict the length of the span.
            </p>} ko={<p>
                왼쪽 문맥만으로 예측하는 causal 모델의 정확도는 0.416이고, 양쪽을 읽는 masked 모델은 0.556이다. Causal 모델로 vocabulary의 모든 단어에 대해 문장 전체의 확률을 비교하면 정확도가 0.690까지 올라가지만, 빈칸마다 한 번이 아니라 1,200번의 계산이 필요하다. 이 방법이 더 정확한
                이유로는 target의 수를 들 수 있다. Causal 모델은 step마다 masked 모델보다 약 7배 많은 target으로 학습한다. Span 모델의 정확도가 가장 낮다. 이 모델도 학습에서 target이 적고, span의 길이까지 예측해야 한다.
            </p>}/>

            <h2>Fine-Tuning</h2>
            <T en={<p>
                For classification, a small output layer is placed on the final states <M x="h_1, \dots, h_n"/> of the pretrained network, and all weights are trained on the labeled examples with a small learning rate:
            </p>} ko={<p>
                분류 문제에서는 pretrained 신경망의 마지막 state <M x="h_1, \dots, h_n"/> 위에 작은 출력 layer를 두고, label이 있는 데이터로 모든 weight를 작은 learning rate로 학습한다.
            </p>}/>
            <Equation x="p(y = 1 \mid x) = \sigma\Big( w \cdot \frac1n \sum_{i=1}^{n} h_i(x; \theta) + b \Big), \qquad \theta_0 = \theta_{\text{pretrained}}" terms={[
                ["h_i(x; \\theta)", t("final state of the transformer at position i", "위치 i에서 transformer의 마지막 state")],
                ["w, b", t("new term: weights and bias of the new output layer", "새로 추가된 항. 새 출력 layer의 weight와 bias")],
                ["\\theta_0", t("initial value of the weights of the network", "신경망 weight의 초깃값")],
                ["n", t("number of input tokens", "입력 token의 수")],
                ["\\sigma", t("logistic function", "logistic 함수")],
            ]}/>
            <T en={<p>
                BERT uses the state of a special first token instead of the mean, GPT the state of the last token, and T5 writes the label as text. The experiment below takes two sentences and asks whether the second follows the first in the same story or comes from
                a random place. BERT used this task as a second pretraining objective, next sentence prediction, and RoBERTa (Liu et al., 2019) removed it without loss. Here it serves only as a labeled task for fine-tuning. None of the models saw it before.
            </p>} ko={<p>
                BERT는 평균 대신 특수한 첫 token의 state를, GPT는 마지막 token의 state를 쓰고, T5는 label을 글로 출력한다. 아래 실험에서는 두 문장을 입력으로 받아 둘째 문장이 같은 이야기에서 첫 문장 바로 다음에 나오는지, 임의의 위치에서 가져온 것인지 판정한다. BERT는 이
                문제를 next sentence prediction이라는 둘째 pretraining 목적함수로 썼고, RoBERTa(Liu et al., 2019)는 이를 빼도 성능이 낮아지지 않음을 보였다. 여기서는 fine-tuning을 위한 label이 있는 task로만 쓴다. 어떤 모델도 이 문제로 pretraining하지 않았다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Accuracy of the sentence-pair task after fine-tuning", "표 3. Fine-tuning 후 문장 쌍 판정의 정확도")}</caption>
                <thead><tr><th>{t("labeled pairs", "label이 있는 쌍")}</th><th>200</th><th>1,000</th><th>5,000</th></tr></thead>
                <tbody>
                    <tr><th>{t("random initial weights", "무작위 초깃값")}</th><td>0.499</td><td>0.521</td><td>0.534 (0.528, 0.537)</td></tr>
                    <tr><th>{t("masked model", "masked 모델")}</th><td>0.495</td><td>0.514</td><td>0.628 (0.609, 0.652)</td></tr>
                    <tr><th>{t("causal model", "causal 모델")}</th><td>0.505</td><td>0.532</td><td>0.630 (0.623, 0.634)</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "Mean of 3 seeds on 4,000 test pairs, with the smallest and the largest value in parentheses. Guessing gives 0.5. AdamW, 600 steps of 32 pairs, learning rate 0.001. The causal model keeps its mask during fine-tuning.",
                "시험용 쌍 4,000개에서 seed 3개의 평균이며, 괄호 안은 최솟값과 최댓값이다. 무작위로 답하면 0.5이다. AdamW로 쌍 32개씩 600 step, learning rate는 0.001이다. Causal 모델은 fine-tuning에서도 mask를 유지한다.")}</p>
            <T en={<p>
                With 5,000 labels, pretraining raises the accuracy from 0.534 to about 0.63, and the masked and the causal model do not differ by more than the variation between seeds. With 200 or 1,000 labels, no initialization is clearly better than guessing.
                In this experiment, the pretrained weights are therefore an advantage only if enough labels are available. The task requires the relation between two sentences, which these small models represent only weakly.
            </p>} ko={<p>
                Label이 5,000개이면 pretraining으로 정확도가 0.534에서 약 0.63으로 높아진다. Masked 모델과 causal 모델의 차이는 seed에 따른 변동보다 크지 않다. Label이 200개나 1,000개이면 어떤 초깃값도 무작위 답보다 뚜렷하게 낫지 않다. 따라서 이 실험에서 pretrained weight의 이점은
                label이 충분할 때에만 나타난다. 이 task에는 두 문장 사이의 관계가 필요한데, 이렇게 작은 모델은 이를 약하게만 나타낸다.
            </p>}/>
            <T en={<p>
                Large causal models can also solve tasks without any change of the weights, if the instruction and a few examples are placed in the prompt (Brown et al., 2020). The page <PageLink slug="instruction-tuning"/> treats the training of models that follow
                instructions.
            </p>} ko={<p>
                큰 causal 모델은 instruction과 몇 개의 예시를 prompt에 넣으면 weight를 바꾸지 않고도 task를 풀 수 있다(Brown et al., 2020). Instruction을 따르는 모델의 학습은 <PageLink slug="instruction-tuning"/> 페이지에서 다룬다.
            </p>}/>

            <Algorithm code={`def pretrain(texts, kind):
    for each step:
        for x in a random batch of windows:
            if kind = masked:
                S ← each position with probability 0.15
                x̃ ← x with S masked, replaced or kept       # 1
                A ← all pairs
            if kind = causal:
                x̃ ← x[1 : T-1];  y ← x[2 : T]                # 2
                A ← {(i, j) : j ≤ i}
            if kind = span:
                spans ← disjoint random runs of x
                x̃ ← x with spans → sentinels, then the spans  # 3
                A ← {(i, j) : j ≤ i or j in the input part}
        scores ← transformer(x̃, A)
        L ← mean over S of -log softmax(scores[i])[y[i]]     # 4
        θ ← adam(θ, ∇L)`} steps={[
                {en: <>The positions are drawn anew each time a window is used, so the same text gives different problems. The unchanged words also count in the loss.</>,
                    ko: <>Window를 쓸 때마다 위치를 새로 뽑으므로 같은 글에서도 매번 다른 문제가 나온다. 그대로 둔 단어도 loss에 포함한다.</>},
                {en: <>One evaluation yields <M x="T - 1"/> targets. The masked objective yields about <M x="0.15\,T"/> at the same cost.</>,
                    ko: <>한 번의 계산으로 target <M x="T - 1"/>개를 얻는다. Masked 목적함수에서는 같은 계산량으로 약 <M x="0.15\,T"/>개를 얻는다.</>},
                {en: <>In the implementation a window contains up to 4 spans of 1 to 5 words, at most one per 8 words. Two spans never touch, since their sentinels would otherwise stand next to each other.</>,
                    ko: <>구현에서는 window마다 1~5단어의 span을 최대 4개, 8단어당 하나 이하로 둔다. 두 span이 붙으면 sentinel이 연속되므로 서로 닿지 않게 한다.</>},
                {en: <>The output matrix is the transposed embedding table, as in BERT and GPT. Positions without a target do not enter the mean. Padding stands at the end and is not read by any other position.</>,
                    ko: <>출력 행렬은 BERT, GPT와 같이 embedding 표의 전치이다. Target이 없는 위치는 평균에 넣지 않는다. Padding은 끝에 두며 다른 위치가 읽지 않는다.</>},
            ]}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Losses are not comparable.</strong> Conditioning on more words cannot increase the entropy, so <M x="H(X_i \mid X_{-i}) \le H(X_i \mid X_{<i})"/>. A lower masked loss does not mean a better model of the text.</li>
                <li><strong>Hidden words are predicted separately.</strong> With several masks the model outputs one marginal per position. The example above shows that independent choices can contradict each other.</li>
                <li><strong>Fixed length of a masked blank.</strong> The number of &lt;mask&gt; tokens must be known in advance. Causal and span models determine the length themselves.</li>
                <li><strong>Scale.</strong> The comparison on this page uses tiny models, one training run per objective and simple stories. It illustrates the objectives and does not rank BERT, GPT and T5. At the same number of steps, the objectives also
                    provide different numbers of targets.</li>
            </ul>} ko={<ul>
                <li><strong>비교할 수 없는 loss.</strong> 조건으로 주어진 단어가 늘어도 entropy는 커지지 않으므로 <M x="H(X_i \mid X_{-i}) \le H(X_i \mid X_{<i})"/>이다. Masked loss가 더 작다고 해서 글에 대한 더 좋은 모델인 것은 아니다.</li>
                <li><strong>따로 예측하는 단어.</strong> 여러 단어를 가리면 모델은 위치마다 marginal 분포를 하나씩 출력한다. 위의 예제와 같이 독립적으로 고른 단어들은 서로 모순될 수 있다.</li>
                <li><strong>길이가 정해진 빈칸.</strong> Masked 모델에서는 &lt;mask&gt;의 수를 미리 알아야 한다. Causal 모델과 span 모델은 길이를 스스로 정한다.</li>
                <li><strong>규모.</strong> 이 페이지의 비교는 매우 작은 모델, 목적함수마다 한 번의 학습, 단순한 이야기로 한 것이다. 목적함수의 차이를 보여 줄 뿐이며 BERT, GPT, T5의 우열을 뜻하지 않는다. Step 수가 같아도 목적함수마다 target의 수가 다르다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/attention/pretraining.py", code: python}, {path: "python/ai/attention/train_pretraining.py", code: training},
                {path: "document/src/engine/pretraining.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>D. Brook, <a href="https://doi.org/10.1093/biomet/51.3-4.481">On the Distinction Between the Conditional Probability and the Joint Probability Approaches in the Specification of Nearest-Neighbour Systems</a>, Biometrika, 1964.</li>
                <li>J. Besag, <a href="https://doi.org/10.2307/2987782">Statistical Analysis of Non-Lattice Data</a>, The Statistician, 1975.</li>
                <li>A. Radford, K. Narasimhan, T. Salimans, I. Sutskever, <a href="https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf">Improving Language Understanding by Generative Pre-Training</a>, 2018.</li>
                <li>J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, <a href="https://arxiv.org/abs/1810.04805">BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding</a>, NAACL, 2019.</li>
                <li>A. Wang, K. Cho, <a href="https://arxiv.org/abs/1902.04094">BERT has a Mouth, and It Must Speak: BERT as a Markov Random Field Language Model</a>, 2019.</li>
                <li>Y. Liu, M. Ott, N. Goyal, J. Du, M. Joshi, et al., <a href="https://arxiv.org/abs/1907.11692">RoBERTa: A Robustly Optimized BERT Pretraining Approach</a>, 2019.</li>
                <li>C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, et al., <a href="https://arxiv.org/abs/1910.10683">Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer</a>, JMLR, 2020.</li>
                <li>T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, et al., <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a>, NeurIPS, 2020.</li>
                <li>R. Eldan, Y. Li, <a href="https://arxiv.org/abs/2305.07759">TinyStories: How Small Can Language Models Be and Still Speak Coherent English?</a>, 2023.</li>
            </ul>
        </>
    )
}

export default Pretraining
