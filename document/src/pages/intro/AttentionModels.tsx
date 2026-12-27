import {T, useTr} from "../../i18n"
import {Equation} from "../../ui/math"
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
                In cross-attention the queries come from one sequence and the keys and values from another. In self-attention all three come from the same sequence. The first page treats cross-attention, the second self-attention.
            </p>} ko={<p>
                Cross-attention에서는 query와 key, value가 서로 다른 sequence에서 나온다. Self-attention에서는 셋이 모두 같은 sequence에서 나온다. 첫 페이지는 cross-attention을, 둘째 페이지는 self-attention을 다룬다.
            </p>}/>

            <PageTable section="attention" questions={{
                "attention": {en: "How does a decoder find the relevant input words?", ko: "Decoder는 관련된 입력 단어를 어떻게 찾는가?"},
                "transformer": {en: "How is a sequence model built without recurrence?", ko: "Recurrence 없이 sequence model을 어떻게 구성하는가?"},
            }}/>
        </>
    )
}

export default AttentionModels
