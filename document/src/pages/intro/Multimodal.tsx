import {T, useTr} from "../../i18n"
import {Equation} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const Multimodal = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Multimodal models process more than one type of data. A vision encoder turns an image into a sequence of vectors, and a language model reads them together with text tokens. A robot policy is obtained when the output vocabulary also contains actions.
            </p>} ko={<p>
                Multimodal model은 두 종류 이상의 데이터를 다룬다. Vision encoder가 이미지를 벡터의 sequence로 바꾸고, language model이 이를 text token과 함께 읽는다. 출력 vocabulary에 action을 추가하면 robot policy가 된다.
            </p>}/>

            <h2>{t("Common Formulation", "공통 정식화")}</h2>
            <Equation x="p_\theta(y_1, \dots, y_m \mid I, \ell) = \prod_{k=1}^{m} p_\theta(y_k \mid I, \ell, y_{<k})" terms={[
                ["I", t("image", "이미지")],
                ["\\ell", t("text input: a question or an instruction", "텍스트 입력. 질문 또는 instruction")],
                ["y_k", t("output token k: a word in a VLM, a word or an action in a VLA", "k번째 출력 token. VLM에서는 단어, VLA에서는 단어 또는 action")],
                ["m", t("number of output tokens", "출력 token의 수")],
                ["\\theta", t("parameters of the model", "모델의 파라미터")],
            ]}/>
            <T en={<p>
                The VLM page trains an image encoder with the contrastive objective of CLIP and connects it to a decoder. The VLA page fine-tunes this model on demonstrations and controls a simulated robot arm.
            </p>} ko={<p>
                VLM 페이지에서는 CLIP의 contrastive objective로 image encoder를 학습하고 decoder에 연결한다. VLA 페이지에서는 이 모델을 demonstration으로 fine-tuning하여 시뮬레이션 로봇 팔을 제어한다.
            </p>}/>

            <PageTable section="multimodal" questions={{
                "vlm": {en: "How does a language model read an image?", ko: "Language model은 이미지를 어떻게 읽는가?"},
                "vla": {en: "How does a vision-language model produce robot actions?", ko: "Vision-language model로 robot action을 어떻게 출력하는가?"},
            }}/>
        </>
    )
}

export default Multimodal
