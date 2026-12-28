import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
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
                This is the language-model factorisation with an image added to the condition. A transformer reads vectors, not images, so the image is first
                converted into <M x="N"/> vectors of the same dimension as the token embeddings. Three components are required:
            </p>} ko={<p>
                이는 language model의 식에 이미지를 조건으로 더한 것이다. Transformer의 입력은 이미지가 아니라 벡터이므로, 먼저 이미지를 token embedding과 차원이 같은
                벡터 <M x="N"/>개로 바꾼다. 필요한 구성 요소는 세 가지이다.
            </p>}/>
            <table>
                <thead><tr><th>{t("Component", "구성 요소")}</th><th>{t("Input and output", "입력과 출력")}</th><th>{t("Shape on these pages", "이 페이지들에서의 크기")}</th></tr></thead>
                <tbody>
                    <tr><th>Image encoder</th><td>{t("pixels to patch vectors", "픽셀을 patch 벡터로")}</td><td><M x="3 \times 32 \times 32 \to 16 \times 64"/></td></tr>
                    <tr><th>Projector</th><td>{t("patch vectors to image tokens", "patch 벡터를 image token으로")}</td><td><M x="16 \times 64 \to 16 \times 96"/></td></tr>
                    <tr><th>Decoder</th><td>{t("image tokens and text to the next token", "image token과 글을 다음 token으로")}</td><td><M x="(16 + n) \times 96 \to |\mathcal{V}|"/></td></tr>
                </tbody>
            </table>
            <T en={<p>
                Here <M x="n"/> is the number of text tokens and <M x="|\mathcal{V}|"/> the size of the vocabulary. The image encoder is trained first, on images
                with captions, because such pairs are far more numerous than images with questions and answers.
            </p>} ko={<p>
                <M x="n"/>은 text token의 수, <M x="|\mathcal{V}|"/>는 vocabulary의 크기이다. Image encoder는 caption이 붙은 이미지로 먼저 학습한다. 이런 쌍은 질문과 답이 붙은 이미지보다
                훨씬 많기 때문이다.
            </p>}/>

            <h2>{t("Answers and Actions", "답과 action")}</h2>
            <T en={<p>
                A VLM and a VLA share the formula but differ in the use of the output. The answer of a VLM ends the computation. The action of a VLA
                changes the scene, and the next image depends on it. An error therefore affects all later inputs, the output must be available at the rate of
                the controller, and the quality is measured by executing the policy and not by comparing its output with a reference. The VLM page trains an
                image encoder with the contrastive objective of CLIP and connects it to a decoder. The VLA page fine-tunes this model on demonstrations and
                controls a simulated robot arm.
            </p>} ko={<p>
                VLM과 VLA는 같은 식을 쓰지만 출력을 쓰는 방식이 다르다. VLM에서는 답이 나오면 계산이 끝난다. VLA의 action은 장면을 바꾸고, 다음 이미지는 그 결과에 의존한다. 따라서 오류가 이후의 모든
                입력에 영향을 주고, 출력은 controller의 주기에 맞추어 나와야 하며, 성능은 출력을 정답과 비교하는 것이 아니라 policy를 실행하여 측정한다. VLM 페이지에서는 CLIP의 contrastive
                objective로 image encoder를 학습하고 decoder에 연결한다. VLA 페이지에서는 이 모델을 demonstration으로 fine-tuning하여 시뮬레이션 로봇 팔을 제어한다.
            </p>}/>

            <PageTable section="multimodal" questions={{
                "vlm": {en: "How does a language model read an image?", ko: "Language model은 이미지를 어떻게 읽는가?"},
                "vla": {en: "How does a vision-language model produce robot actions?", ko: "Vision-language model로 robot action을 어떻게 출력하는가?"},
            }}/>
        </>
    )
}

export default Multimodal
