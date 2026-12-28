import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
import {PageLink} from "../../ui/PageLink"
import PageTable from "../../ui/PageTable"

const Representation = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A representation is the vector that an encoder computes for an input. Its value is measured on tasks that were not known when the encoder was trained: a simple model on top of the representation should solve them with few labels. This section treats
                objectives that train such encoders from images without labels.
            </p>} ko={<p>
                Representation은 encoder가 입력에 대해 계산하는 벡터이다. 그 가치는 encoder를 학습할 때 알려지지 않았던 task에서 측정한다. Representation 위의 단순한 모델이 적은 label로 그 task를 풀 수 있어야 한다. 이 section에서는 label이 없는 이미지로 이러한 encoder를 학습하는
                목적함수를 다룬다.
            </p>}/>

            <h2>{t("Evaluation with a Linear Probe", "Linear probe를 이용한 평가")}</h2>
            <Equation x="\min_{V, c}\; \frac1n \sum_{i=1}^{n} -\log \operatorname{softmax}\big( V e_\theta(x_i) + c \big)_{y_i}, \qquad \theta \text{ fixed}" terms={[
                ["e_\\theta", t("pretrained encoder, whose weights are not changed", "pretrained encoder. Weight를 바꾸지 않는다")],
                ["V, c", t("weights and bias of the linear classifier, the only trained parameters", "linear classifier의 weight와 bias. 학습하는 파라미터는 이것뿐이다")],
                ["(x_i, y_i)", t("labeled images of the task", "task의 label이 있는 이미지")],
                ["n", t("number of labeled images", "label이 있는 이미지의 수")],
            ]}/>
            <T en={<p>
                The problem is a convex softmax regression, as on the page <PageLink slug="linear-models"/>, so its result depends on the representation and hardly on the training procedure of the probe. If <M x="\theta"/> is trained as well, starting from the pretrained
                weights, the procedure is called fine-tuning. It usually gives a higher accuracy and measures the initialization instead of the fixed representation.
            </p>} ko={<p>
                이 문제는 <PageLink slug="linear-models"/> 페이지에서 다룬 convex softmax regression이다. 따라서 결과는 representation에 의존하고, probe를 학습하는 방법에는 거의 의존하지 않는다. Pretrained weight에서 시작하여 <M x="\theta"/>까지 학습하는 것을 fine-tuning이라 한다. 보통
                정확도가 더 높지만, 고정된 representation이 아니라 초깃값의 품질을 측정하는 것이다.
            </p>}/>

            <h2>{t("Sources of the Target", "Target을 얻는 방법")}</h2>
            <table>
                <thead><tr><th/><th>target</th><th>{t("page", "페이지")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("supervised", "supervised 학습")}</th><td>{t("a label for every input", "입력마다 주어진 label")}</td><td><PageLink slug="cnn"/></td></tr>
                    <tr><th>{t("masked or causal prediction of text", "글의 masked 예측과 causal 예측")}</th><td>{t("the removed or the next token", "제거한 token 또는 다음 token")}</td><td><PageLink slug="pretraining"/></td></tr>
                    <tr><th>{t("self-supervised learning on images", "이미지의 self-supervised learning")}</th><td>{t("a second view of the image or a masked part of it", "이미지의 두 번째 view 또는 masked 부분")}</td><td><PageLink slug="self-supervised"/></td></tr>
                    <tr><th>{t("alignment of images and text", "이미지와 글의 align")}</th><td>{t("the caption of the image", "이미지의 caption")}</td><td><PageLink slug="vlm"/></td></tr>
                </tbody>
            </table>
            <T en={<p>
                Text provides a finite vocabulary, so the prediction of a token is a classification. An image has no such vocabulary. The objective must therefore define what counts as a correct prediction: the same pixels, the same embedding, or the choice of the right
                image among others. If the target is itself computed by the trained network, a constant output satisfies the objective, and the method needs a mechanism that excludes this solution.
            </p>} ko={<p>
                글에는 유한한 vocabulary가 있으므로 token의 예측은 분류 문제이다. 이미지에는 그런 vocabulary가 없다. 따라서 무엇을 맞는 예측으로 볼 것인지를 목적함수가 정해야 한다. 같은 픽셀, 같은 embedding, 또는 여러 이미지 중 맞는 것의 선택이 기준이 된다. Target을 학습 중인 network가
                계산하면 상수 출력도 목적함수를 만족하므로, 이 해를 배제하는 장치가 필요하다.
            </p>}/>

            <PageTable section="representation" questions={{
                "self-supervised": {en: "How is an image encoder trained without labels, and what prevents constant embeddings?", ko: "Label 없이 image encoder를 어떻게 학습하며, embedding이 상수가 되는 것을 무엇이 막는가?"},
            }}/>
        </>
    )
}

export default Representation
