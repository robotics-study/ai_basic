import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import EmbeddingLab from "../views/EmbeddingLab"
import NgramLab from "../views/NgramLab"
import vectors from "../../../python/ai/sequence/embeddings.py?raw"
import grams from "../../../python/ai/sequence/ngram.py?raw"
import neural from "../../../python/ai/sequence/train_neural_lm.py?raw"
import typescript from "../engine/ngram.ts?raw"

const WordEmbeddings = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A language model assigns probabilities to texts. This page begins with the n-gram model, whose parameters are ratios of counts, and shows why these counts must be smoothed. It then replaces the
                table of counts by a function of word vectors. The vectors can also be trained on their own, by skip-gram with negative sampling or by GloVe. Both methods are shown to approximate the
                logarithm of co-occurrence statistics.
            </p>} ko={<p>
                Language model은 글에 확률을 부여한다. 먼저 파라미터가 횟수의 비율인 n-gram 모델을 다루고, 이 횟수에 smoothing이 필요한 이유를 설명한다. 다음으로 횟수의 표를 word vector의 함수로 대체한다. Word
                vector만 따로 학습할 수도 있으며, 대표적인 방법이 negative sampling을 쓰는 skip-gram과 GloVe이다. 두 방법 모두 co-occurrence 통계의 로그를 근사한다는 것을 보인다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Let <M x="\mathcal{V}"/> be a vocabulary of <M x="V"/> words and <M x="w_1, \dots, w_T"/> a text over it. Words outside the vocabulary are replaced by one entry, written &lt;unk&gt;. By the product rule, the
                probability of the text is a product of conditional probabilities of single words. A model of these conditional probabilities is evaluated on text that was not used for training:
            </p>} ko={<p>
                <M x="\mathcal{V}"/>를 단어 <M x="V"/>개로 이루어진 vocabulary, <M x="w_1, \dots, w_T"/>를 이 vocabulary로 적은 글이라 하자. Vocabulary에 없는 단어는 모두 &lt;unk&gt;로 바꾼다. 확률의 곱셈 정리에 의해
                글의 확률은 단어 하나에 대한 조건부 확률의 곱이다. 이 조건부 확률을 나타내는 모델은 학습에 사용하지 않은 글로 평가한다.
            </p>}/>
            <Equation x="p(w_{1:T}) = \prod_{t=1}^{T} p(w_t \mid w_{<t}), \qquad \operatorname{PPL} = \exp\!\Big( -\frac1T \sum_{t=1}^{T} \log p(w_t \mid w_{<t}) \Big)" terms={[
                ["w_t", t("word at position t", "위치 t의 단어")],
                ["w_{<t}", t("words before position t", "위치 t보다 앞의 단어")],
                ["T", t("number of words of the text", "글의 단어 수")],
                ["\\operatorname{PPL}", t("new term: perplexity, the reciprocal of the geometric mean of the probabilities", "새로 추가된 항. Perplexity. 확률의 기하평균의 역수")],
            ]}/>
            <T en={<p>
                A model that assigns the probability <M x="1/V"/> to every word has the perplexity <M x="V"/>. A single word with probability 0 makes the perplexity infinite. The page <PageLink slug="llm"/> shows that the
                expected logarithm of the perplexity is the entropy of the text plus a Kullback-Leibler divergence, so no model can fall below the exponential of the entropy. Shannon (1951) estimated this
                entropy for English from predictions made by people.
            </p>} ko={<p>
                모든 단어에 확률 <M x="1/V"/>을 부여하는 모델의 perplexity는 <M x="V"/>이다. 한 단어의 확률만 0이어도 perplexity는 무한대가 된다. <PageLink slug="llm"/> 페이지에서 보이듯이 perplexity의 로그의 기댓값은 글의
                entropy와 Kullback-Leibler divergence의 합이다. 따라서 어떤 모델의 perplexity도 entropy의 지수 함수값보다 작을 수 없다. Shannon(1951)은 사람이 다음 글자를 예측한 결과로 영어의 entropy를 추정했다.
            </p>}/>

            <h2>{t("n-Gram Models", "n-gram 모델")}</h2>
            <Definition title={t("n-gram model", "n-gram 모델")}>
                <T en={<p>
                    An n-gram model of order <M x="n"/> assumes that a word depends only on the <M x="n - 1"/> words before it, the context <M x="h"/>:{" "}
                    <M x="p(w_t \mid w_{<t}) = p(w_t \mid h_t)"/> with <M x="h_t = w_{t-n+1:t-1}"/>. The parameters are the probabilities <M x="p(w \mid h)"/>, one for every context and word.
                </p>} ko={<p>
                    차수가 <M x="n"/>인 n-gram 모델은 단어가 바로 앞의 단어 <M x="n - 1"/>개, 즉 context <M x="h"/>에만 의존한다고 가정한다. 식으로는 <M x="h_t = w_{t-n+1:t-1}"/>일 때{" "}
                    <M x="p(w_t \mid w_{<t}) = p(w_t \mid h_t)"/>이다. 파라미터는 context와 단어의 모든 쌍에 대한 확률 <M x="p(w \mid h)"/>이다.
                </p>}/>
            </Definition>
            <Theorem title={t("maximum-likelihood estimate", "maximum likelihood 추정")}>
                <T en={<p>For every context that occurs in the training text, the likelihood of the text is largest for the relative frequencies</p>}
                   ko={<p>학습 글에 나온 모든 context에 대해, 글의 likelihood를 최대로 하는 값은 상대 빈도이다.</p>}/>
                <Equation x="p_{\text{ML}}(w \mid h) = \frac{c(h, w)}{c(h)}, \qquad c(h) = \sum_{w \in \mathcal{V}} c(h, w)" terms={[
                    ["c(h, w)", t("new term: number of times that the word w follows the context h in the training text", "새로 추가된 항. 학습 글에서 단어 w가 context h 다음에 나온 횟수")],
                    ["c(h)", t("number of times that h is followed by any word", "h 다음에 단어가 나온 전체 횟수")],
                    ["h", t("context, the n − 1 preceding words", "context. 앞의 단어 n − 1개")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Collecting equal factors, the log-likelihood is <M x="\sum_h \sum_w c(h, w) \log p(w \mid h)"/>. The contexts have separate parameters, so each inner sum can be maximized alone. Dividing it by{" "}
                    <M x="c(h)"/> gives
                </p>} ko={<p>
                    같은 인자끼리 모으면 log-likelihood는 <M x="\sum_h \sum_w c(h, w) \log p(w \mid h)"/>이다. Context마다 파라미터가 따로 있으므로 안쪽 합을 각각 최대화하면 된다. 이를 <M x="c(h)"/>로 나누면 다음과 같다.
                </p>}/>
                <Equation x="\sum_w p_{\text{ML}}(w \mid h) \log p(w \mid h) = \sum_w p_{\text{ML}} \log p_{\text{ML}} - \operatorname{KL}\big( p_{\text{ML}}(\cdot \mid h) \,\|\, p(\cdot \mid h) \big)" terms={[
                    ["p_{\\text{ML}}", t("relative frequencies in the training text", "학습 글에서의 상대 빈도")],
                    ["p(\\cdot \\mid h)", t("any distribution over the vocabulary", "vocabulary에 대한 임의의 분포")],
                    ["\\operatorname{KL}", t("Kullback-Leibler divergence, which is at least 0", "Kullback-Leibler divergence. 0 이상이다")],
                ]}/>
                <T en={<p>The first term does not depend on <M x="p"/>, and the divergence is 0 only for <M x="p = p_{\text{ML}}"/>.</p>}
                   ko={<p>첫째 항은 <M x="p"/>에 의존하지 않고, divergence는 <M x="p = p_{\text{ML}}"/>일 때만 0이다.</p>}/>
            </Proof>
            <Example title={t("four sentences", "네 문장")}>
                <T en={<p>
                    The initial training text of Figure 1 consists of four sentences with 13 different words, including the sentence end &lt;end&gt;, so <M x="V = 14"/> with &lt;unk&gt;. The word <em>the</em> occurs 8 times and is followed by <em>robot</em> three
                    times, by <em>red</em> twice, and by <em>blue</em>, <em>arm</em> and <em>table</em> once each. Hence <M x="p_{\text{ML}}(\text{red} \mid \text{the}) = 2/8"/>. The word <em>arm</em> occurs once and is followed by{" "}
                    <em>moves</em>, so <M x="p_{\text{ML}}(\text{picks} \mid \text{arm}) = 0"/>. The sentence &ldquo;the arm picks the red ball&rdquo; therefore has the probability 0 and an infinite perplexity.
                </p>} ko={<p>
                    그림 1의 처음 학습 글은 네 문장이며, 문장 끝 &lt;end&gt;를 포함하여 서로 다른 단어 13개가 나온다. &lt;unk&gt;를 더하면 <M x="V = 14"/>이다. <em>the</em>는 8번 나오고 그다음에 <em>robot</em>이 세 번, <em>red</em>가 두 번,{" "}
                    <em>blue</em>, <em>arm</em>, <em>table</em>이 한 번씩 나온다. 따라서 <M x="p_{\text{ML}}(\text{red} \mid \text{the}) = 2/8"/>이다. <em>arm</em>은 한 번 나오고 그다음 단어는 <em>moves</em>이므로{" "}
                    <M x="p_{\text{ML}}(\text{picks} \mid \text{arm}) = 0"/>이다. 그러므로 문장 &ldquo;the arm picks the red ball&rdquo;의 확률은 0이고 perplexity는 무한대이다.
                </p>}/>
            </Example>
            <T en={<p>
                The number of parameters grows as <M x="V^n"/>. With 2,000 words there are <M x="8 \cdot 10^9"/> trigrams, far more than the words of the training text used below. Most of the possible n-grams have the count 0
                although many of them are correct English.
            </p>} ko={<p>
                파라미터의 수는 <M x="V^n"/>으로 증가한다. 단어가 2,000개이면 trigram은 <M x="8 \cdot 10^9"/>개로, 아래에서 쓰는 학습 글의 단어 수보다 훨씬 많다. 가능한 n-gram의 대부분은 올바른 영어 표현이더라도 횟수가 0이다.
            </p>}/>

            <h2>Smoothing</h2>
            <T en={<p>
                Smoothing moves probability from observed to unobserved n-grams. The simplest rule adds a constant <M x="k > 0"/> to every count.
            </p>} ko={<p>
                Smoothing은 관측된 n-gram의 확률 일부를 관측되지 않은 n-gram으로 옮긴다. 가장 단순한 규칙은 모든 횟수에 상수 <M x="k > 0"/>를 더하는 것이다.
            </p>}/>
            <Theorem title={t("add-k smoothing as a posterior mean", "posterior mean으로서의 add-k smoothing")}>
                <T en={<p>
                    Let the prior density of <M x="p(\cdot \mid h)"/> be the symmetric Dirichlet density, proportional to <M x="\prod_w p(w \mid h)^{k-1}"/>. The mean of the posterior distribution is
                </p>} ko={<p>
                    <M x="p(\cdot \mid h)"/>의 prior density가 <M x="\prod_w p(w \mid h)^{k-1}"/>에 비례하는 symmetric Dirichlet density라 하자. Posterior 분포의 평균은 다음과 같다.
                </p>}/>
                <Equation x="p_{\text{add}}(w \mid h) = \frac{c(h, w) + k}{c(h) + kV}" terms={[
                    ["k", t("new term: constant added to every count", "새로 추가된 항. 모든 횟수에 더하는 상수")],
                    ["V", t("size of the vocabulary", "vocabulary의 크기")],
                    ["c(h, w),\\, c(h)", t("counts of the n-gram and of its context", "n-gram의 횟수와 그 context의 횟수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The likelihood of the words after <M x="h"/> is <M x="\prod_w p(w \mid h)^{c(h, w)}"/>. Its product with the prior density is proportional to{" "}
                    <M x="\prod_w p(w \mid h)^{c(h, w) + k - 1}"/>, a Dirichlet density with the parameters <M x="a_w = c(h, w) + k"/>. The mean of a Dirichlet distribution is{" "}
                    <M x="a_w / \sum_v a_v"/>, and <M x="\sum_v a_v = c(h) + kV"/>.
                </p>} ko={<p>
                    <M x="h"/> 다음에 나온 단어들의 likelihood는 <M x="\prod_w p(w \mid h)^{c(h, w)}"/>이다. 이를 prior density와 곱하면 <M x="\prod_w p(w \mid h)^{c(h, w) + k - 1}"/>에 비례하며, 이는 파라미터가{" "}
                    <M x="a_w = c(h, w) + k"/>인 Dirichlet density이다. Dirichlet 분포의 평균은 <M x="a_w / \sum_v a_v"/>이고 <M x="\sum_v a_v = c(h) + kV"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                In the example with <M x="k = 1"/>, the probability of <em>picks</em> after <em>arm</em> becomes <M x="1/15"/>, and that of <em>red</em> after <em>the</em> falls from 0.25 to{" "}
                <M x="3/22 = 0.136"/>. The rule gives the same probability to all unseen words, whatever their frequency. The estimates of lower order contain better information. Interpolation (Jelinek &amp; Mercer, 1980) mixes
                them recursively. Let <M x="h'"/> be the context without its first word:
            </p>} ko={<p>
                위 예제에서 <M x="k = 1"/>이면 <em>arm</em> 다음에 <em>picks</em>가 나올 확률은 <M x="1/15"/>이 되고, <em>the</em> 다음에 <em>red</em>가 나올 확률은 0.25에서 <M x="3/22 = 0.136"/>으로 줄어든다. 이 규칙은 관측되지
                않은 모든 단어에 빈도와 관계없이 같은 확률을 준다. 더 나은 정보는 낮은 차수의 추정값에 있다. Interpolation(Jelinek &amp; Mercer, 1980)은 이를 재귀적으로 섞는다. 첫 단어를 뺀 context를 <M x="h'"/>이라 하면 다음과 같다.
            </p>}/>
            <Equation x="p_{\text{int}}(w \mid h) = \lambda\, p_{\text{ML}}(w \mid h) + (1 - \lambda)\, p_{\text{int}}(w \mid h')" terms={[
                ["\\lambda", t("new term: weight of the higher order, 0 ≤ λ ≤ 1, chosen on held-out text", "새로 추가된 항. 높은 차수의 weight. 0 ≤ λ ≤ 1이며 학습에 쓰지 않은 글로 정한다")],
                ["h'", t("context without its first word", "첫 단어를 뺀 context")],
                ["p_{\\text{ML}}", t("relative frequencies", "상대 빈도")],
            ]}/>
            <T en={<p>
                The recursion ends with the uniform distribution <M x="1/V"/>. Kneser-Ney smoothing (Kneser &amp; Ney, 1995) subtracts a constant discount from each positive count and distributes the removed mass according to a
                different distribution <M x="q"/> of lower order:
            </p>} ko={<p>
                재귀는 균등 분포 <M x="1/V"/>에서 끝난다. Kneser-Ney smoothing(Kneser &amp; Ney, 1995)은 0보다 큰 횟수마다 일정한 값을 빼고, 줄어든 만큼의 확률을 낮은 차수의 다른 분포 <M x="q"/>에 따라 나눈다.
            </p>}/>
            <Equation x="p_{\text{KN}}(w \mid h) = \frac{\max(c(h, w) - D,\, 0)}{c(h)} + \frac{D\, N_{1+}(h\,\cdot)}{c(h)}\, q(w \mid h')" terms={[
                ["D", t("new term: discount, 0 < D ≤ 1", "새로 추가된 항. Discount. 0 < D ≤ 1")],
                ["N_{1+}(h\\,\\cdot)", t("new term: number of different words that follow h", "새로 추가된 항. h 다음에 나온 서로 다른 단어의 수")],
                ["q(w \\mid h')", t("distribution of lower order", "낮은 차수의 분포")],
                ["c(h, w),\\, c(h)", t("counts of the n-gram and of its context", "n-gram의 횟수와 그 context의 횟수")],
            ]}/>
            <T en={<p>
                The second fraction is the mass that the discount has removed, so the probabilities have the sum 1. The choice of <M x="q"/> follows from a requirement on the marginal distribution.
            </p>} ko={<p>
                둘째 분수는 discount로 줄어든 확률의 합이므로 전체 확률의 합은 1이다. <M x="q"/>는 marginal 분포에 대한 조건으로 정해진다.
            </p>}/>
            <Theorem title={t("continuation counts", "continuation count")}>
                <T en={<p>
                    Let <M x="n = 2"/> and let <M x="N"/> be the number of bigrams of the training text. The model reproduces the frequencies of single words, <M x="\sum_h \frac{c(h)}{N}\, p_{\text{KN}}(w \mid h) = \frac{c(\cdot, w)}{N}"/> for
                    every <M x="w"/>, exactly if
                </p>} ko={<p>
                    <M x="n = 2"/>이고 학습 글의 bigram이 <M x="N"/>개라 하자. 모델이 단어 하나의 빈도를 재현할 필요충분조건, 즉 모든 <M x="w"/>에 대해{" "}
                    <M x="\sum_h \frac{c(h)}{N}\, p_{\text{KN}}(w \mid h) = \frac{c(\cdot, w)}{N}"/>일 필요충분조건은 다음과 같다.
                </p>}/>
                <Equation x="q(w) = \frac{N_{1+}(\cdot\, w)}{N_{1+}(\cdot\,\cdot)}" terms={[
                    ["N_{1+}(\\cdot\\, w)", t("new term: number of different words that precede w, the continuation count", "새로 추가된 항. w 앞에 나온 서로 다른 단어의 수. Continuation count라고 한다")],
                    ["N_{1+}(\\cdot\\,\\cdot)", t("number of different bigrams", "서로 다른 bigram의 수")],
                    ["c(\\cdot, w)", t("number of bigrams that end with w", "w로 끝나는 bigram의 수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Positive counts are at least 1, so <M x="\max(c - D, 0) = c - D"/> for each of them. Multiplying the marginal sum by <M x="N"/> gives
                </p>} ko={<p>
                    0보다 큰 횟수는 1 이상이므로 <M x="\max(c - D, 0) = c - D"/>이다. Marginal 합에 <M x="N"/>을 곱하면 다음과 같다.
                </p>}/>
                <Equation x="\begin{aligned} \sum_h c(h)\, p_{\text{KN}}(w \mid h) &= \sum_{h:\, c(h, w) > 0} \big( c(h, w) - D \big) + D\, q(w) \sum_h N_{1+}(h\,\cdot) \\ &= c(\cdot, w) - D\, N_{1+}(\cdot\, w) + D\, q(w)\, N_{1+}(\cdot\,\cdot) \end{aligned}" terms={[
                    ["h", t("context, here a single word", "context. 여기서는 단어 하나")],
                    ["D", t("discount", "discount")],
                    ["q(w)", t("distribution of lower order, to be determined", "구하려는 낮은 차수의 분포")],
                ]}/>
                <T en={<p>This equals <M x="c(\cdot, w)"/> if and only if the last two terms cancel, which is the stated formula.</p>}
                   ko={<p>이 값이 <M x="c(\cdot, w)"/>와 같을 필요충분조건은 마지막 두 항이 소거되는 것이며, 이것이 위의 식이다.</p>}/>
            </Proof>
            <T en={<p>
                In the example, <em>robot</em> occurs 3 times among 29 words but only after <em>the</em>. Its continuation probability is <M x="1/18"/>, whereas its relative frequency is <M x="3/29"/>. After a word that has not been followed by{" "}
                <em>robot</em>, the smaller value is appropriate, because most occurrences of <em>robot</em> are already explained by <em>the</em>. For higher orders the same argument leads to continuation counts at every lower level. The implementation
                discounts the lowest level as well and adds the uniform distribution, since a word of the vocabulary could otherwise have the probability 0. The marginal condition then holds only approximately. Chen &amp; Goodman (1999) compare these and
                further methods.
            </p>} ko={<p>
                위 예제에서 <em>robot</em>은 29개 단어 중 3번 나오지만 항상 <em>the</em> 다음에 나온다. 상대 빈도는 <M x="3/29"/>이고 continuation 확률은 <M x="1/18"/>이다. <em>robot</em>이 이어진 적 없는 단어 다음에서는 작은 값이
                적절하다. <em>robot</em>이 나온 횟수는 대부분 <em>the</em>로 이미 설명되기 때문이다. 더 높은 차수에서는 같은 논리로 모든 하위 차수에 continuation count를 쓴다. 구현에서는 가장 낮은 차수에도 discount를 적용하고 균등
                분포를 더한다. 그러지 않으면 vocabulary의 단어라도 확률이 0일 수 있기 때문이다. 이 경우 marginal 조건은 근사적으로만 성립한다. Chen &amp; Goodman(1999)은 이 방법들과 다른 여러 방법을 비교했다.
            </p>}/>
            <NgramLab/>
            <table>
                <caption>{t("Table 1. Perplexity on held-out text", "표 1. 학습에 사용하지 않은 글의 perplexity")}</caption>
                <thead><tr><th>{t("order n", "차수 n")}</th><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th></tr></thead>
                <tbody>
                    <tr><th>maximum likelihood</th><td>213.9</td><td>∞</td><td>∞</td><td>∞</td><td>∞</td></tr>
                    <tr><th>add-k</th><td>213.9</td><td>35.1</td><td>26.8</td><td>50.0</td><td>120.0</td></tr>
                    <tr><th>interpolation</th><td>218.8</td><td>36.1</td><td>21.2</td><td>18.6</td><td>18.4</td></tr>
                    <tr><th>Kneser–Ney</th><td>213.9</td><td>34.4</td><td>19.4</td><td>16.3</td><td>15.5</td></tr>
                    <tr><th>{t("maximum likelihood, training text", "maximum likelihood, 학습 글")}</th><td>212.5</td><td>30.9</td><td>12.0</td><td>5.2</td><td>2.7</td></tr>
                    <tr><th>{t("different n-grams in the training text", "학습 글에 나온 서로 다른 n-gram")}</th><td>2,000</td><td>154,426</td><td>778,739</td><td>1,803,245</td><td>2,760,793</td></tr>
                    <tr><th>{t("share of unseen n-grams in the test text", "시험 글에서 처음 보는 n-gram의 비율")}</th><td>0%</td><td>1.7%</td><td>10.7%</td><td>29.3%</td><td>49.4%</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "Short stories (Eldan & Li, 2023), 4,769,429 training words, vocabulary of 2,000. The constant of each method was chosen on the first half of the held-out text, and the perplexity was measured on the second half with 264,734 words. The row for the training text uses its first 264,734 words.",
                "짧은 이야기(Eldan & Li, 2023), 학습 단어 4,769,429개, vocabulary 2,000개. 각 방법의 상수는 학습에 사용하지 않은 글의 앞 절반으로 정하고, perplexity는 264,734단어인 뒤 절반에서 측정했다. 학습 글의 행은 처음 264,734단어에서 측정했다.")}</p>
            <T en={<p>
                For the maximum-likelihood estimate, the perplexity on the training text falls to 2.7 with increasing order, whereas on new text it is infinite. Half of the 5-grams of the test text never occur in the training text. With add-k smoothing the best
                order is 3, since the uniform distribution of the added counts dominates for rare contexts. Kneser-Ney smoothing improves up to order 5, and it has the smallest perplexity for every order above 1.
            </p>} ko={<p>
                Maximum likelihood 추정에서는 차수를 높일수록 학습 글의 perplexity가 2.7까지 낮아지지만 새로운 글에서는 무한대이다. 시험 글에 나온 5-gram의 절반은 학습 글에 한 번도 나오지 않는다. Add-k smoothing은 차수가 3일 때 가장 좋다. 드문 context에서는 더해진 횟수의 균등
                분포가 결과를 지배하기 때문이다. Kneser-Ney smoothing은 차수 5까지 계속 좋아지며, 2 이상의 모든 차수에서 perplexity가 가장 작다.
            </p>}/>

            <h2>{t("A Neural Language Model", "Neural language model")}</h2>
            <T en={<p>
                An n-gram model treats all words as unrelated symbols. The counts after &ldquo;the dog&rdquo; carry no information about &ldquo;the cat&rdquo;. Bengio et al. (2003) represent each word by a trained vector and compute the
                distribution from the vectors of the context:
            </p>} ko={<p>
                N-gram 모델은 모든 단어를 서로 관계없는 기호로 취급한다. &ldquo;the dog&rdquo; 다음의 횟수는 &ldquo;the cat&rdquo;에 대해 아무 정보도 주지 않는다. Bengio et al.(2003)은 단어마다 학습하는 벡터를 두고, context의 벡터로
                분포를 계산한다.
            </p>}/>
            <Equation x="x = \big[ C_{w_{t-n+1}}; \dots; C_{w_{t-1}} \big], \qquad p(\cdot \mid h_t) = \operatorname{softmax}\big( b + U \tanh(d + H x) \big)" terms={[
                ["C \\in \\mathbb{R}^{V \\times m}", t("new term: table of word vectors, one row of m numbers per word", "새로 추가된 항. Word vector의 표. 단어마다 숫자 m개로 된 행이 하나 있다")],
                ["x", t("concatenation of the n − 1 vectors of the context", "context의 벡터 n − 1개를 이어 붙인 벡터")],
                ["H, d", t("weights and bias of the hidden layer", "hidden layer의 weight와 bias")],
                ["U, b", t("weights and bias of the output layer", "출력 layer의 weight와 bias")],
            ]}/>
            <T en={<p>
                The row of <M x="C"/> for a word is called its embedding. Selecting a row equals multiplying a one-hot vector by <M x="C"/>, so the table is trained by backpropagation like any other layer. The number of parameters is{" "}
                <M x="Vm + (n-1)mq + q + qV + V"/> with <M x="q"/> hidden units and grows linearly in <M x="V"/> and in <M x="n"/>. If two words have similar vectors, a smooth function of the vectors gives similar predictions
                after both. A sentence seen with one word thus also changes the prediction after the other.
            </p>} ko={<p>
                단어에 해당하는 <M x="C"/>의 행을 그 단어의 embedding이라고 한다. 행을 고르는 것은 one-hot 벡터에 <M x="C"/>를 곱하는 것과 같으므로 이 표도 다른 layer처럼 backpropagation으로 학습한다. Hidden unit이{" "}
                <M x="q"/>개일 때 파라미터의 수는 <M x="Vm + (n-1)mq + q + qV + V"/>이고 <M x="V"/>와 <M x="n"/>에 선형으로 증가한다. 두 단어의 벡터가 비슷하면 벡터에 대한 매끄러운 함수의 예측도 비슷하다. 따라서 한 단어가
                나온 문장으로 학습하면 다른 단어 다음의 예측도 함께 바뀐다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Neural language model and n-gram model with the same context", "표 2. 같은 context를 쓰는 neural language model과 n-gram 모델")}</caption>
                <thead><tr><th>{t("context", "context")}</th><th>{t("2 words", "단어 2개")}</th><th>{t("4 words", "단어 4개")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("Kneser–Ney, perplexity (Table 1)", "Kneser–Ney, perplexity (표 1)")}</th><td>19.4</td><td>15.5</td></tr>
                    <tr><th>{t("neural language model, perplexity", "neural language model, perplexity")}</th><td>22.0</td><td>18.0</td></tr>
                    <tr><th>{t("different n-grams stored", "저장하는 서로 다른 n-gram")}</th><td>778,739</td><td>2,760,793</td></tr>
                    <tr><th>{t("parameters of the neural model", "neural model의 파라미터")}</th><td>675,024</td><td>707,792</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "The same training and test words as in Table 1. Word vectors with 64 numbers, 256 hidden units, 6,000 steps of Adam with 1,024 windows each, one run per context.",
                "학습과 시험에 쓴 단어는 표 1과 같다. Word vector는 64차원, hidden unit은 256개이다. Adam으로 6,000 step, step마다 window 1,024개, context마다 1회 학습.")}</p>
            <T en={<p>
                After this short training, the neural model has a larger perplexity than Kneser-Ney smoothing for both contexts. Its size, however, hardly grows with the context, whereas the number of stored n-grams more than triples. Bengio et al. (2003) report a
                lower perplexity for their neural models than for smoothed n-gram models on the Brown corpus, which is smaller than this text and has a larger vocabulary.
            </p>} ko={<p>
                이 짧은 학습에서는 두 context 모두 neural model의 perplexity가 Kneser-Ney smoothing보다 크다. 그러나 context가 길어져도 neural model의 크기는 거의 늘지 않는 반면, 저장해야 하는 n-gram의 수는 세 배 이상으로 늘어난다. Bengio et al.(2003)은 이 글보다 작고
                vocabulary는 더 큰 Brown corpus에서 neural model의 perplexity가 smoothing을 쓴 n-gram 모델보다 낮다고 보고했다.
            </p>}/>

            <h2>Skip-Gram</h2>
            <T en={<p>
                If only the vectors are needed, the prediction task can be simplified. Skip-gram (Mikolov et al., 2013) predicts the words in a window around a word. The training data are pairs of a word <M x="w"/> and a context word{" "}
                <M x="c"/> at a distance of at most <M x="L"/> positions. Each word has two vectors, one for each role:
            </p>} ko={<p>
                벡터만 필요하다면 예측 문제를 단순하게 만들 수 있다. Skip-gram(Mikolov et al., 2013)은 한 단어로 주변 window 안의 단어를 예측한다. 학습 데이터는 단어 <M x="w"/>와, 거리가 <M x="L"/> 이하인 context 단어{" "}
                <M x="c"/>의 쌍이다. 단어마다 두 역할에 대한 벡터가 하나씩 있다.
            </p>}/>
            <Equation x="p(c \mid w) = \frac{\exp(u_w \cdot v_c)}{\sum_{c' \in \mathcal{V}} \exp(u_w \cdot v_{c'})}" terms={[
                ["u_w \\in \\mathbb{R}^m", t("new term: vector of w as the given word", "새로 추가된 항. 주어진 단어로서 w의 벡터")],
                ["v_c \\in \\mathbb{R}^m", t("new term: vector of c as a context word", "새로 추가된 항. Context 단어로서 c의 벡터")],
                ["c'", t("index over all words of the vocabulary", "vocabulary의 모든 단어에 대한 index")],
            ]}/>
            <T en={<p>
                The derivative of <M x="-\log p(c \mid w)"/> with respect to <M x="u_w"/> is <M x="\sum_{c'} p(c' \mid w)\, v_{c'} - v_c"/>. Each pair thus costs <M x="O(Vm)"/> operations. Negative sampling replaces the
                classification over <M x="V"/> words by the binary decision whether a pair comes from the text or was formed with a random context word:
            </p>} ko={<p>
                <M x="u_w"/>에 대한 <M x="-\log p(c \mid w)"/>의 미분은 <M x="\sum_{c'} p(c' \mid w)\, v_{c'} - v_c"/>이다. 따라서 쌍 하나의 계산량은 <M x="O(Vm)"/>이다. Negative sampling은 단어 <M x="V"/>개에 대한 분류를, 쌍이 글에서
                나왔는지 무작위 context 단어로 만들었는지에 대한 이진 판정으로 대체한다.
            </p>}/>
            <Equation x="\ell(w, c) = -\log \sigma(u_w \cdot v_c) - \sum_{i=1}^{k} \log \sigma(-u_w \cdot v_{c_i}), \qquad c_i \sim q" terms={[
                ["\\sigma(s)", <T en={<>logistic function <M x="1/(1 + e^{-s})"/></>} ko={<>logistic 함수 <M x="1/(1 + e^{-s})"/></>}/>],
                ["k", t("new term: number of negative samples per pair", "새로 추가된 항. 쌍마다 뽑는 negative sample의 수")],
                ["q", t("new term: distribution of the negative samples, the word frequencies raised to the power 3/4 and normalized", "새로 추가된 항. Negative sample의 분포. 단어 빈도를 3/4제곱하고 normalize한 값")],
                ["c_i", t("negative sample i", "i번째 negative sample")],
            ]}/>
            <T en={<p>One pair now costs <M x="O(km)"/>. The optimum of the expected loss is known in closed form.</p>}
               ko={<p>이제 쌍 하나의 계산량은 <M x="O(km)"/>이다. 기대 loss의 최적해는 식으로 구할 수 있다.</p>}/>
            <Theorem title={t("optimum of negative sampling", "negative sampling의 최적해")}>
                <T en={<p>
                    Let <M x="p(w, c)"/> be the distribution of the pairs in the text and <M x="p(w)"/> its marginal. Among all functions <M x="s(w, c)"/> in place of <M x="u_w \cdot v_c"/>, the expected loss has the unique minimizer
                </p>} ko={<p>
                    글에서 얻은 쌍의 분포를 <M x="p(w, c)"/>, 그 marginal을 <M x="p(w)"/>라 하자. <M x="u_w \cdot v_c"/> 대신 임의의 함수 <M x="s(w, c)"/>를 허용하면, 기대 loss의 최솟점은 유일하며 다음과 같다.
                </p>}/>
                <Equation x="s^\star(w, c) = \log \frac{p(c \mid w)}{q(c)} - \log k" terms={[
                    ["s^\\star(w, c)", t("optimal score of the pair", "쌍의 최적 score")],
                    ["p(c \\mid w)", t("share of the context word c among the pairs with w", "w를 포함한 쌍 가운데 context 단어가 c인 비율")],
                    ["q(c)", t("probability of c as a negative sample", "c가 negative sample로 뽑힐 확률")],
                    ["k", t("number of negative samples", "negative sample의 수")],
                ]}/>
                <T en={<p>
                    If <M x="q"/> equals the marginal <M x="p(c)"/>, the score is the pointwise mutual information <M x="\operatorname{PMI}(w, c) = \log \frac{p(w, c)}{p(w)\,p(c)}"/> minus <M x="\log k"/>.
                </p>} ko={<p>
                    <M x="q"/>가 marginal <M x="p(c)"/>와 같으면 score는 pointwise mutual information <M x="\operatorname{PMI}(w, c) = \log \frac{p(w, c)}{p(w)\,p(c)}"/>에서 <M x="\log k"/>를 뺀 값이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The negative samples are independent of <M x="c"/>, so the expected loss is a sum over all pairs of
                </p>} ko={<p>
                    Negative sample은 <M x="c"/>와 독립이므로 기대 loss는 모든 쌍에 대한 다음 값의 합이다.
                </p>}/>
                <Equation x="f(s) = -a \log \sigma(s) - b \log \sigma(-s), \qquad a = p(w, c), \quad b = k\, p(w)\, q(c)" terms={[
                    ["s", t("score of the pair (w, c)", "쌍 (w, c)의 score")],
                    ["a", t("frequency of the pair in the text", "글에서 쌍의 빈도")],
                    ["b", t("expected frequency of the pair among the negative samples", "negative sample에서 쌍의 기대 빈도")],
                ]}/>
                <T en={<p>
                    With <M x="\sigma' = \sigma(1 - \sigma)"/> the derivative is <M x="f'(s) = -a\,(1 - \sigma(s)) + b\, \sigma(s) = (a + b)\, \sigma(s) - a"/>. It increases strictly in <M x="s"/> and vanishes for{" "}
                    <M x="\sigma(s) = a/(a + b)"/>, that is <M x="e^s = a/b"/>. Inserting <M x="a"/> and <M x="b"/> gives the formula. The scores of different pairs are independent variables, so minimizing each term minimizes the sum.
                </p>} ko={<p>
                    <M x="\sigma' = \sigma(1 - \sigma)"/>이므로 미분은 <M x="f'(s) = -a\,(1 - \sigma(s)) + b\, \sigma(s) = (a + b)\, \sigma(s) - a"/>이다. 이 값은 <M x="s"/>에 대해 순증가하고{" "}
                    <M x="\sigma(s) = a/(a + b)"/>, 즉 <M x="e^s = a/b"/>에서 0이다. <M x="a"/>와 <M x="b"/>를 대입하면 위의 식을 얻는다. 쌍마다 score가 독립적인 변수이므로 각 항을 최소화하면 합도 최소가 된다.
                </p>}/>
            </Proof>
            <Example title={t("two words and two contexts", "두 단어와 두 context")}>
                <T en={<p>
                    Let the pair counts be 6 and 2 for the first word and 2 and 6 for the second. Both contexts have the frequency <M x="1/2"/>, so with <M x="q = p(c)"/> and <M x="k = 1"/> the optimal scores are{" "}
                    <M x="\log \tfrac{6/8}{1/2} = \log 1.5 = 0.405"/> and <M x="\log \tfrac{2/8}{1/2} = -0.693"/>. The mean loss per pair is 1.319, compared with <M x="2 \log 2 = 1.386"/> for scores of 0. With{" "}
                    <M x="k = 5"/> all scores decrease by <M x="\log 5 = 1.609"/>. If a pair never occurs, then <M x="a = 0"/> and the optimal score is <M x="-\infty"/>.
                </p>} ko={<p>
                    쌍의 횟수가 첫째 단어에서 6과 2, 둘째 단어에서 2와 6이라 하자. 두 context의 빈도는 모두 <M x="1/2"/>이다. <M x="q = p(c)"/>, <M x="k = 1"/>이면 최적 score는{" "}
                    <M x="\log \tfrac{6/8}{1/2} = \log 1.5 = 0.405"/>와 <M x="\log \tfrac{2/8}{1/2} = -0.693"/>이다. 쌍당 평균 loss는 1.319이며, score가 모두 0일 때의 값은 <M x="2 \log 2 = 1.386"/>이다. <M x="k = 5"/>이면
                    모든 score가 <M x="\log 5 = 1.609"/>만큼 작아진다. 한 번도 나오지 않은 쌍은 <M x="a = 0"/>이므로 최적 score가 <M x="-\infty"/>이다.
                </p>}/>
            </Example>
            <T en={<p>
                Levy &amp; Goldberg (2014) concluded that skip-gram with negative sampling factorizes a matrix of shifted pointwise mutual information into <M x="U V^{\top}"/>. The factorization has rank at most <M x="m"/>, so the optimum is
                reached exactly only if the matrix permits it. With <M x="m < V"/>, the loss weights the errors, and frequent pairs are fitted more accurately than rare ones. Table 3 measures the difference for the text of the demonstration.
            </p>} ko={<p>
                Levy &amp; Goldberg(2014)는 이로부터 negative sampling을 쓰는 skip-gram이 shifted pointwise mutual information의 행렬을 <M x="U V^{\top}"/>로 분해한다고 결론지었다. 이 분해의 rank는 <M x="m"/> 이하이므로 행렬이
                허용할 때에만 최적해에 정확히 도달한다. <M x="m < V"/>이면 loss가 오차에 weight를 주어, 자주 나온 쌍을 드문 쌍보다 더 정확히 맞춘다. 표 3은 실험에 쓴 글에서 측정한 차이이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Scores after 1,000 steps compared with the optimum of the theorem", "표 3. 1,000 step 학습한 뒤의 score와 정리의 최적해 비교")}</caption>
                <thead><tr><th>{t("dimension m", "차원 m")}</th><th>{t("loss per pair", "쌍당 loss")}</th><th>{t("weighted root mean square difference", "weighted RMS 차이")}</th><th>{t("correlation", "상관계수")}</th></tr></thead>
                <tbody>
                    <tr><th>16</th><td>2.373</td><td>0.595</td><td>0.422</td></tr>
                    <tr><th>64</th><td>2.302</td><td>0.338</td><td>0.582</td></tr>
                    <tr><th>256</th><td>2.270</td><td>0.162</td><td>0.783</td></tr>
                    <tr><th>{t("theorem", "정리")}</th><td>2.256</td><td>0</td><td>1</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "2,000 words, window L = 5, k = 5, noise exponent 3/4. The difference is weighted by the frequency of the pairs. The correlation gives equal weight to all pairs that occur.",
                "단어 2,000개, window L = 5, k = 5, noise의 지수 3/4. 차이는 쌍의 빈도로 weight를 준 값이고, 상관계수는 한 번이라도 나온 모든 쌍에 같은 weight를 준 값이다.")}</p>

            <h2>GloVe</h2>
            <T en={<p>
                Pennington et al. (2014) start from ratios of co-occurrence probabilities. Let <M x="X_{ij}"/> be the weighted number of times that word <M x="j"/> occurs near word <M x="i"/>, and <M x="P_{ij} = X_{ij} / X_i"/> with{" "}
                <M x="X_i = \sum_j X_{ij}"/>. Whether a word <M x="j"/> is related to <M x="i"/> rather than to <M x="k"/> is visible in the ratio <M x="P_{ij}/P_{kj}"/>. If differences of word vectors are to represent such ratios, a
                function <M x="F"/> must satisfy
            </p>} ko={<p>
                Pennington et al.(2014)은 co-occurrence 확률의 비율에서 출발한다. 단어 <M x="j"/>가 단어 <M x="i"/> 근처에 나온 횟수에 거리별 weight를 준 값을 <M x="X_{ij}"/>라 하고, <M x="X_i = \sum_j X_{ij}"/>,{" "}
                <M x="P_{ij} = X_{ij} / X_i"/>라 하자. 단어 <M x="j"/>가 <M x="k"/>보다 <M x="i"/>와 관련이 큰지는 비율 <M x="P_{ij}/P_{kj}"/>에 나타난다. Word vector의 차가 이 비율을 나타내려면 어떤 함수 <M x="F"/>가 다음을
                만족해야 한다.
            </p>}/>
            <Equation x="F\big( (u_i - u_k) \cdot v_j \big) = \frac{P_{ij}}{P_{kj}}" terms={[
                ["u_i, u_k", t("vectors of the two words that are compared", "비교하는 두 단어의 벡터")],
                ["v_j", t("vector of the context word j", "context 단어 j의 벡터")],
                ["P_{ij}", t("new term: share of j among the words near i", "새로 추가된 항. i 근처의 단어 가운데 j의 비율")],
                ["F", t("function to be determined", "구하려는 함수")],
            ]}/>
            <T en={<p>
                The choice <M x="F = \exp"/> turns differences into ratios and is satisfied by <M x="u_i \cdot v_j = \log P_{ij} = \log X_{ij} - \log X_i"/>. The term <M x="\log X_i"/> does not depend on <M x="j"/> and becomes a
                bias <M x="b_i"/>. A second bias <M x="\tilde b_j"/> restores the symmetry between the two roles of a word. The resulting condition is fitted by weighted least squares:
            </p>} ko={<p>
                <M x="F = \exp"/>이면 차가 비율이 되고, <M x="u_i \cdot v_j = \log P_{ij} = \log X_{ij} - \log X_i"/>가 조건을 만족한다. <M x="\log X_i"/>는 <M x="j"/>에 의존하지 않으므로 bias <M x="b_i"/>로 둔다. 둘째 bias{" "}
                <M x="\tilde b_j"/>를 더하면 단어의 두 역할이 대칭이 된다. 이 조건을 weighted least squares로 맞춘다.
            </p>}/>
            <Equation x="J = \sum_{i, j:\, X_{ij} > 0} f(X_{ij}) \big( u_i \cdot v_j + b_i + \tilde b_j - \log X_{ij} \big)^2, \qquad f(x) = \min\big( (x / x_{\max})^{3/4},\, 1 \big)" terms={[
                ["X_{ij}", t("weighted number of co-occurrences", "거리별 weight를 준 co-occurrence 횟수")],
                ["b_i, \\tilde b_j", t("biases of the word and of the context word", "단어와 context 단어의 bias")],
                ["f", t("new term: weight that limits the influence of rare pairs", "새로 추가된 항. 드문 쌍의 영향을 줄이는 weight")],
                ["x_{\\max}", t("count above which the weight is 1, here 100", "weight가 1이 되는 횟수. 여기서는 100")],
                ["J", t("objective", "목적함수")],
            ]}/>
            <T en={<p>
                Both methods fit an inner product to the logarithm of a co-occurrence statistic. If the biases are fixed to <M x="b_i = \log X_i - \log \sum_{l} X_l"/> and <M x="\tilde b_j = \log X_j"/>, the target of the inner product in GloVe is the pointwise mutual
                information. Differences remain in the weighting and in the treatment of pairs that never occur. GloVe ignores them, whereas negative sampling pushes their scores down.
            </p>} ko={<p>
                두 방법 모두 내적을 co-occurrence 통계의 로그에 맞춘다. Bias를 <M x="b_i = \log X_i - \log \sum_{l} X_l"/>, <M x="\tilde b_j = \log X_j"/>로 고정하면 GloVe에서 내적의 target은 pointwise mutual information이
                된다. 남는 차이는 weight를 주는 방식과 한 번도 나오지 않은 쌍의 처리이다. GloVe는 이러한 쌍을 무시하고, negative sampling은 그 score를 낮춘다.
            </p>}/>

            <h2>{t("Similarity and Analogies", "Similarity와 analogy")}</h2>
            <T en={<p>
                The similarity of two words is measured by the cosine of the angle between their vectors, <M x="\cos(u_a, u_b) = \frac{u_a \cdot u_b}{\lVert u_a \rVert \lVert u_b \rVert}"/>. Words that occur near the same words have similar rows of
                scores and therefore similar vectors. An analogy question &ldquo;<M x="a"/> is to <M x="b"/> as <M x="c"/> is to ?&rdquo; is answered by the word whose vector has the largest cosine with <M x="u_b - u_a + u_c"/> (Mikolov et al., 2013). The theorem
                states when this can succeed. At the optimum,
            </p>} ko={<p>
                두 단어의 similarity는 벡터 사이 각의 cosine, 즉 <M x="\cos(u_a, u_b) = \frac{u_a \cdot u_b}{\lVert u_a \rVert \lVert u_b \rVert}"/>로 잰다. 같은 단어들 근처에 나오는 단어는 score의 행이 비슷하므로 벡터도 비슷하다.
                &ldquo;<M x="a"/>와 <M x="b"/>의 관계는 <M x="c"/>와 무엇의 관계와 같은가&rdquo;라는 analogy 질문에는 <M x="u_b - u_a + u_c"/>와 cosine이 가장 큰 단어로 답한다(Mikolov et al., 2013). 이 방법이 성립하는 조건은 위의 정리로
                알 수 있다. 최적해에서는 다음이 성립한다.
            </p>}/>
            <Equation x="(u_b - u_a) \cdot v_x = \log \frac{p(x \mid b)}{p(x \mid a)} \qquad \text{for every context word } x" terms={[
                ["u_a, u_b", t("vectors of the first two words of the question", "질문의 앞 두 단어의 벡터")],
                ["v_x", t("vector of the context word x", "context 단어 x의 벡터")],
                ["p(x \\mid a)", t("share of x among the pairs with a", "a를 포함한 쌍 가운데 context 단어가 x인 비율")],
            ]}/>
            <T en={<p>
                since <M x="q"/> and <M x="k"/> cancel. If the vectors <M x="v_x"/> span <M x="\mathbb{R}^m"/>, then <M x="u_b - u_a = u_d - u_c"/> holds exactly when <M x="p(x \mid b)/p(x \mid a) = p(x \mid d)/p(x \mid c)"/> for all{" "}
                <M x="x"/>. This is a strong condition on the text. The usual evaluation also excludes the three given words from the answers. Linzen (2016) observed that without this exclusion the answer is often <M x="c"/> or{" "}
                <M x="b"/> itself, because the difference vector is short.
            </p>} ko={<p>
                <M x="q"/>와 <M x="k"/>가 소거되기 때문이다. 벡터 <M x="v_x"/>들이 <M x="\mathbb{R}^m"/>을 span하면, <M x="u_b - u_a = u_d - u_c"/>일 필요충분조건은 모든 <M x="x"/>에 대해{" "}
                <M x="p(x \mid b)/p(x \mid a) = p(x \mid d)/p(x \mid c)"/>인 것이다. 이는 글에 대한 강한 조건이다. 또 통상적인 평가에서는 주어진 세 단어를 답에서 제외한다. Linzen(2016)은 제외하지 않으면 차 벡터가 짧아서 <M x="c"/>나{" "}
                <M x="b"/> 자체가 답이 되는 경우가 많다고 보고했다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                Vectors of dimension 64 were trained with negative sampling on the 4,769,429 words of the training part of the short stories (Eldan &amp; Li, 2023) that are also used on the page <PageLink slug="llm"/>. The view shows them along the three directions of
                largest variance. They contain 15.7% of the total variance. The neighbors are therefore computed in the full space and need not be the closest points of the picture.
            </p>} ko={<p>
                <PageLink slug="llm"/> 페이지에서도 쓰는 짧은 이야기(Eldan &amp; Li, 2023) 가운데 학습에 쓰는 4,769,429개 단어에서 negative sampling으로 64차원 벡터를 학습했다. 그림은 분산이 가장 큰 세 방향으로 나타낸 것이다. 이 세 방향의 분산은 전체의 15.7%이다. 따라서
                neighbor는 전체 공간에서 계산하며, 그림에서 가장 가까운 점이 아닐 수 있다.
            </p>}/>
            <EmbeddingLab/>
            <table>
                <caption>{t("Table 4. Share of correct first answers to analogy questions", "표 4. Analogy 질문에서 첫째 답이 맞은 비율")}</caption>
                <thead>
                    <tr><th rowSpan={2}>{t("relation", "관계")}</th><th rowSpan={2}>{t("questions", "질문 수")}</th><th colSpan={2}>negative sampling</th><th colSpan={2}>GloVe</th></tr>
                    <tr><th>{t("given words excluded", "주어진 단어 제외")}</th><th>{t("not excluded", "제외하지 않음")}</th><th>{t("given words excluded", "주어진 단어 제외")}</th><th>{t("not excluded", "제외하지 않음")}</th></tr>
                </thead>
                <tbody>
                    <tr><th>{t("gender (boy, girl)", "성별 (boy, girl)")}</th><td>90</td><td>0.667</td><td>0.211</td><td>0.778</td><td>0.267</td></tr>
                    <tr><th>{t("plural (cat, cats)", "복수형 (cat, cats)")}</th><td>132</td><td>0.803</td><td>0.636</td><td>0.553</td><td>0.417</td></tr>
                    <tr><th>{t("past tense (go, went)", "과거형 (go, went)")}</th><td>132</td><td>0.583</td><td>0.326</td><td>0.477</td><td>0.235</td></tr>
                </tbody>
            </table>
            <p className="hint">{t(
                "All ordered pairs of 10 gender pairs, 12 noun pairs and 12 verb pairs written for this measurement. Dimension 64, 1,000 steps, one run. The GloVe vectors are the sums of the two vectors of a word, as in the paper.",
                "이 측정을 위해 정한 성별 쌍 10개, 명사 쌍 12개, 동사 쌍 12개에서 순서가 있는 모든 조합. 64차원, 1,000 step, 학습 1회. GloVe는 논문과 같이 단어의 두 벡터를 더한 값을 쓴다.")}</p>
            <T en={<p>
                The exclusion of the given words accounts for a large part of the result. For the gender pairs it raises the share for negative sampling from 0.211 to 0.667. The questions are few and
                the words frequent, so the table does not rank the two methods in general. Levy et al. (2015) found that the choice of hyperparameters affects such comparisons more than the choice of the algorithm.
            </p>} ko={<p>
                주어진 단어를 제외하는 규칙이 결과의 큰 부분을 차지한다. 성별 쌍에서는 이 규칙 때문에 negative sampling의 비율이 0.211에서 0.667로 높아진다. 질문이 적고 자주 나오는 단어만 썼으므로 이 표로 두 방법의 우열을 일반적으로 정할 수는
                없다. Levy et al.(2015)은 이러한 비교에서 알고리즘보다 hyperparameter의 선택이 더 큰 영향을 준다고 보고했다.
            </p>}/>

            <Algorithm code={`def train(text, V, m, L, k):
    q ← counts(text) ** 0.75;  q ← q / sum(q)
    U ~ small random (V × m);  C ← zeros(V × m)
    for each position t in text:
        l ~ uniform{1, ..., L}                          # 1
        for each c in text[t-l : t+l], c ≠ position t:
            N ← k samples from q                        # 2
            g ← σ(U[w] · C[c]) - 1
            δ ← g · C[c]
            C[c] ← C[c] - η g · U[w]
            for n in N:
                g ← σ(U[w] · C[n])
                δ ← δ + g · C[n]
                C[n] ← C[n] - η g · U[w]
            U[w] ← U[w] - η δ                           # 3
    return U                                            # 4`} steps={[
                {en: <>Drawing the size of the window gives a pair at distance <M x="d"/> the expected weight <M x="(L + 1 - d)/L"/>. Closer words count more.</>,
                    ko: <>Window의 크기를 무작위로 정하면 거리가 <M x="d"/>인 쌍의 기대 weight는 <M x="(L + 1 - d)/L"/>이다. 가까운 단어일수록 weight가 크다.</>},
                {en: <>A negative sample can coincide with <M x="c"/>. The theorem already accounts for this case, because its proof uses the distribution <M x="q"/> without excluding any word.</>,
                    ko: <>Negative sample이 <M x="c"/>와 같을 수도 있다. 정리의 증명은 어떤 단어도 제외하지 않은 분포 <M x="q"/>를 쓰므로 이 경우도 포함한다.</>},
                {en: <>The step costs <M x="O((k + 1) m)"/> operations and changes <M x="k + 2"/> vectors. The softmax would require <M x="O(Vm)"/>.</>,
                    ko: <>한 step의 계산량은 <M x="O((k + 1) m)"/>이고 벡터 <M x="k + 2"/>개가 바뀐다. Softmax를 쓰면 <M x="O(Vm)"/>이 필요하다.</>},
                {en: <>The loss depends on the text only through the pair counts. The implementation of this page uses the counts and the expectation over <M x="q"/> in every step, with Adam and a cosine schedule. This is possible for 2,000 words, removes the
                    sampling noise and makes the comparison with the theorem exact in its setting. For large vocabularies the table of <M x="V^2"/> pairs does not fit into memory, and the sampled version is used.</>,
                    ko: <>Loss는 쌍의 횟수를 통해서만 글에 의존한다. 이 페이지의 구현은 매 step에서 모든 횟수와 <M x="q"/>에 대한 기댓값을 쓰며, optimizer는 cosine schedule을 적용한 Adam이다. 단어가 2,000개이므로 가능한 방법이고, sampling noise가 없어
                        정리와 직접 비교할 수 있다. Vocabulary가 크면 쌍 <M x="V^2"/>개의 표를 메모리에 둘 수 없으므로 위의 sampling 방식을 쓴다.</>},
            ]}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>One vector per word.</strong> A word with several meanings, such as <em>ring</em>, has a single vector that mixes them. In Figure 2 its neighbors include <em>bell</em>, <em>necklace</em> and <em>phone</em>. The state of a <PageLink slug="transformer"/> at a position depends on the sentence and
                    separates the meanings. The page <PageLink slug="pretraining"/> trains such representations.</li>
                <li><strong>Distribution is not meaning.</strong> Words with opposite meanings, such as <em>big</em> and <em>small</em>, occur in similar contexts and obtain similar vectors. Their cosine similarity here is 0.69.</li>
                <li><strong>Dependence on the text.</strong> The vectors describe the stories used for training. Associations of the text, including social stereotypes, are contained in the counts and therefore in the vectors.</li>
                <li><strong>Fixed context.</strong> The n-gram model and the model of Bengio et al. ignore all words before the window. The <PageLink slug="rnn"/> page introduces a state that can carry information over any distance.</li>
                <li><strong>Unknown words.</strong> All words outside the vocabulary share one vector. Subword tokens on the page <PageLink slug="llm"/> remove this limit.</li>
            </ul>} ko={<ul>
                <li><strong>단어마다 벡터 하나.</strong> <em>ring</em>처럼 뜻이 여러 개인 단어도 벡터는 하나이며 여러 뜻이 섞인다. 그림 2에서 <em>ring</em>의 neighbor에는 <em>bell</em>, <em>necklace</em>, <em>phone</em>이 함께 있다. <PageLink slug="transformer"/>에서 한 위치의 state는 문장에 의존하므로 뜻을 구분할 수 있다. 이러한
                    표현을 학습하는 방법은 <PageLink slug="pretraining"/> 페이지에서 다룬다.</li>
                <li><strong>분포와 의미의 차이.</strong> <em>big</em>과 <em>small</em>처럼 뜻이 반대인 단어도 비슷한 context에 나오므로 벡터가 비슷하다. 이 모델에서 두 단어의 cosine similarity는 0.69이다.</li>
                <li><strong>글에 대한 의존.</strong> 벡터는 학습에 쓴 이야기의 통계를 나타낸다. 사회적 고정관념을 포함하여 글에 있는 연관성은 횟수에 들어 있고, 따라서 벡터에도 들어 있다.</li>
                <li><strong>고정된 context.</strong> N-gram 모델과 Bengio et al.의 모델은 window 앞의 단어를 모두 무시한다. <PageLink slug="rnn"/> 페이지에서는 임의의 거리에 걸쳐 정보를 전달할 수 있는 state를 도입한다.</li>
                <li><strong>모르는 단어.</strong> Vocabulary에 없는 단어는 모두 벡터 하나를 공유한다. <PageLink slug="llm"/> 페이지의 subword token은 이 제한을 없앤다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/sequence/ngram.py", code: grams}, {path: "python/ai/sequence/train_neural_lm.py", code: neural},
                {path: "python/ai/sequence/embeddings.py", code: vectors}, {path: "document/src/engine/ngram.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>C. E. Shannon, <a href="https://doi.org/10.1002/j.1538-7305.1951.tb01366.x">Prediction and Entropy of Printed English</a>, Bell System Technical Journal, 1951.</li>
                <li>F. Jelinek, R. L. Mercer, Interpolated Estimation of Markov Source Parameters from Sparse Data, Pattern Recognition in Practice, 1980.</li>
                <li>R. Kneser, H. Ney, <a href="https://doi.org/10.1109/ICASSP.1995.479394">Improved Backing-Off for M-Gram Language Modeling</a>, ICASSP, 1995.</li>
                <li>S. F. Chen, J. Goodman, <a href="https://doi.org/10.1006/csla.1999.0128">An Empirical Study of Smoothing Techniques for Language Modeling</a>, Computer Speech &amp; Language, 1999.</li>
                <li>Y. Bengio, R. Ducharme, P. Vincent, C. Jauvin, <a href="https://jmlr.org/papers/v3/bengio03a.html">A Neural Probabilistic Language Model</a>, Journal of Machine Learning Research, 2003.</li>
                <li>T. Mikolov, K. Chen, G. Corrado, J. Dean, <a href="https://arxiv.org/abs/1301.3781">Efficient Estimation of Word Representations in Vector Space</a>, 2013.</li>
                <li>T. Mikolov, I. Sutskever, K. Chen, G. Corrado, J. Dean, <a href="https://arxiv.org/abs/1310.4546">Distributed Representations of Words and Phrases and their Compositionality</a>, NIPS, 2013.</li>
                <li>J. Pennington, R. Socher, C. D. Manning, <a href="https://doi.org/10.3115/v1/D14-1162">GloVe: Global Vectors for Word Representation</a>, EMNLP, 2014.</li>
                <li>O. Levy, Y. Goldberg, <a href="https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html">Neural Word Embedding as Implicit Matrix Factorization</a>, NIPS, 2014.</li>
                <li>O. Levy, Y. Goldberg, I. Dagan, <a href="https://doi.org/10.1162/tacl_a_00134">Improving Distributional Similarity with Lessons Learned from Word Embeddings</a>, TACL, 2015.</li>
                <li>T. Linzen, <a href="https://arxiv.org/abs/1606.07736">Issues in Evaluating Semantic Spaces Using Word Analogies</a>, RepEval, 2016.</li>
                <li>R. Eldan, Y. Li, <a href="https://arxiv.org/abs/2305.07759">TinyStories: How Small Can Language Models Be and Still Speak Coherent English?</a>, 2023.</li>
            </ul>
        </>
    )
}

export default WordEmbeddings
