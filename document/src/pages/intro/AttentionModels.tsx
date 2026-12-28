import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const AttentionModels = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A recurrent encoder has to store a whole sequence in one vector. Attention removes this limit: at every step the model computes weights over all input positions and reads their weighted sum. The transformer uses attention in place of recurrence, so all positions can be processed in parallel during training.
            </p>} ko={<p>
                Recurrent encoder는 sequence 전체를 벡터 하나에 담아야 한다. Attention은 이 제한을 없앤다. 모델은 step마다 모든 입력 위치에 대한 weight를 계산하고 weighted sum을 읽는다. Transformer는 recurrence 대신 attention을 쓰므로 학습할 때 모든 위치를 병렬로 처리할 수 있다.
            </p>}/>

            <h2>{t("Scaled Dot-Product Attention", "Scaled dot-product attention")}</h2>
            <Equation x="\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left( \frac{Q K^\top}{\sqrt{d}} \right) V" terms={[
                ["Q", t("queries, one row per output position", "query. 출력 위치마다 한 행")],
                ["K", t("keys, one row per input position", "key. 입력 위치마다 한 행")],
                ["V", t("values, one row per input position", "value. 입력 위치마다 한 행")],
                ["d", t("dimension of queries and keys", "query와 key의 차원")],
            ]}/>
            <T en={<p>
                Each row of the result belongs to one query. The inner products of the query with all keys are scores, the softmax turns
                them into non-negative weights with sum 1, and the output is the average of the values with these weights. The division by{" "}
                <M x="\sqrt{d}"/> keeps the scores in a range in which the softmax has a useful gradient. The operation is defined for any number of keys, so
                the length of the input is not fixed. It involves no recurrence, and all rows can be computed at the same time.
            </p>} ko={<p>
                결과의 각 행은 query 하나에 대응한다. Query와 모든 key의 내적이 score이고, softmax가 이를 0 이상이며 합이 1인 weight로 바꾸며, 출력은 이
                weight로 구한 value의 평균이다. <M x="\sqrt{d}"/>로 나누면 score가 softmax의 gradient가 충분히 큰 범위에 머문다. 이 연산은 key의 수에
                관계없이 정의되므로 입력의 길이가 고정되지 않는다. Recurrence가 없으므로 모든 행을 동시에 계산할 수 있다.
            </p>}/>

            <h2>{t("Cross-Attention, Self-Attention and Recurrence", "Cross-attention, self-attention, recurrence")}</h2>
            <T en={<p>
                In cross-attention the queries come from one sequence and the keys and values from another. In self-attention all three come from the same sequence. The first page treats cross-attention, the second self-attention. The third page compares three objectives for training a transformer on text without labels. The fourth applies the transformer to images, whose patches take the place of words.
                Attention does not depend on the order of the keys, so the order must be contained in the vectors themselves: through a recurrent encoder on the first page,
                and through position embeddings on the second.
            </p>} ko={<p>
                Cross-attention에서는 query와 key, value가 서로 다른 sequence에서 나온다. Self-attention에서는 셋이 모두 같은 sequence에서 나온다. 첫 페이지는 cross-attention을, 둘째 페이지는 self-attention을 다룬다. 셋째 페이지에서는 label이 없는 글로 transformer를 학습하는 세 목적함수를 비교한다. 넷째 페이지는 이미지의 patch를 단어처럼 다루어 transformer를 이미지에 적용한다. Attention의 결과는 key의 순서에 의존하지 않으므로 순서 정보는 벡터에 들어 있어야 한다. 첫 페이지에서는
                recurrent encoder가, 둘째 페이지에서는 position embedding이 그 역할을 한다.
            </p>}/>
            <table>
                <thead><tr><th></th><th>recurrent layer</th><th>self-attention layer</th></tr></thead>
                <tbody>
                    <tr><th>{t("steps between two positions at distance k", "거리가 k인 두 위치 사이의 step 수")}</th><td><M x="k"/></td><td>1</td></tr>
                    <tr><th>{t("operations for length n", "길이 n에 대한 연산량")}</th><td><M x="O(n d^2)"/></td><td><M x="O(n^2 d + n d^2)"/></td></tr>
                    <tr><th>{t("operations that must run in sequence", "순서대로 실행해야 하는 연산")}</th><td><M x="O(n)"/></td><td><M x="O(1)"/></td></tr>
                    <tr><th>{t("memory while generating", "생성할 때의 메모리")}</th><td><M x="O(d)"/></td><td><M x="O(nd)"/></td></tr>
                </tbody>
            </table>
            <T en={<p>
                The table applies to one layer of dimension <M x="d"/>. The short path between distant positions avoids the product of many
                Jacobians, which causes the vanishing gradient of recurrent networks. The price is a cost that grows quadratically with the length, and a memory during
                generation that grows with the length instead of remaining constant.
            </p>} ko={<p>
                표는 차원이 <M x="d"/>인 layer 하나에 대한 것이다. 먼 위치 사이의 경로가 짧으므로 recurrent network에서 vanishing gradient의 원인이 되는
                많은 Jacobian의 곱을 피할 수 있다. 대신 계산량이 길이의 제곱에 비례하고, 생성할 때의 메모리도 일정하지 않고 길이에 비례하여 증가한다.
            </p>}/>

            <PageTable section="attention" questions={{
                "attention": {en: "How does a decoder find the relevant input words, and how is this trained?", ko: "Decoder는 관련된 입력 단어를 어떻게 찾으며, 이를 어떻게 학습하는가?"},
                "transformer": {en: "How is a sequence model built without recurrence?", ko: "Recurrence 없이 sequence model을 어떻게 구성하는가?"},
                "pretraining": {en: "What do BERT, GPT and T5 learn from text without labels?", ko: "BERT, GPT, T5는 label이 없는 글에서 무엇을 학습하는가?"},
                "vision-transformer": {en: "How does a transformer classify an image, and which assumption of a CNN does it lack?", ko: "Transformer는 이미지를 어떻게 분류하며, CNN의 어떤 가정이 없는가?"},
            }}/>
        </>
    )
}

export default AttentionModels
