import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import VlmLab from "../views/VlmLab"
import clip from "../../../python/ai/multimodal/clip.py?raw"
import vlm from "../../../python/ai/multimodal/vlm.py?raw"
import typescript from "../engine/vlm.ts?raw"

const Vlm = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A vision-language model (VLM) answers questions about images in text. Most current models combine two parts that are
                trained separately: an image encoder that was pretrained to align images with text, and a language model. This page
                builds both parts on small synthetic scenes for which every answer can be checked. CLIP aligns images and captions,
                and a decoder that reads the image tokens of the frozen encoder describes scenes and answers questions about them.
            </p>} ko={<p>
                VLM(vision-language model)은 이미지에 대한 질문에 글로 답한다. 현재 모델 대부분은 따로 학습한 두 부분을 결합한다. 하나는 이미지와 글을 align하도록
                pretraining한 image encoder이고, 다른 하나는 language model이다. 이 페이지에서는 모든 답을 확인할 수 있는 작은 합성 장면으로 두 부분을 만든다.
                CLIP이 이미지와 caption을 align하고, frozen encoder의 image token을 읽는 decoder가 장면을 설명하고 질문에 답한다.
            </p>}/>
            <T en={<p>
                A scene is a 32×32 image divided into four cells. Each cell is empty or holds one of four shapes in one of four colours, with a
                small random offset, size and noise during training. Captions and answers follow from the scene, for example “a red circle at
                the top left and a blue square at the bottom right”. Training uses scenes of one to three objects.
            </p>} ko={<p>
                장면은 네 칸으로 나뉜 32×32 이미지이다. 각 칸은 비어 있거나, 네 가지 색 중 하나로 칠한 네 가지 도형 중 하나를 담는다. 학습 중에는 위치, 크기, noise를 조금씩
                무작위로 바꾼다. Caption과 답은 장면에서 정해진다. 예를 들면 “a red circle at the top left and a blue square at the bottom
                right”이다. 학습에는 물체가 1~3개인 장면을 쓴다.
            </p>}/>

            <h2>Vision Transformer</h2>
            <T en={<p>
                The Vision Transformer (ViT) treats an image as a sequence (Dosovitskiy et al., 2020). It cuts the image into patches, maps each
                patch linearly to a vector, and prepends a learned class token:
            </p>} ko={<p>
                Vision Transformer(ViT)는 이미지를 sequence로 다룬다(Dosovitskiy et al., 2020). 이미지를 patch로 자르고, 각 patch를 선형 변환으로
                벡터에 대응시킨 뒤, 학습되는 class token을 맨 앞에 붙인다.
            </p>}/>
            <Equation x="z^{(0)} = \big[\, x_{\text{cls}};\; W_p\, \operatorname{vec}(P_1) + b_p;\; \dots;\; W_p\, \operatorname{vec}(P_{16}) + b_p \,\big] + E_{\text{pos}}" terms={[
                ["P_i", t("new term: the i-th patch of 8×8 pixels in raster order, with three colour channels", "새로 추가된 항. raster order로 i번째인 8×8 픽셀 patch. 색 채널은 세 개")],
                ["\\operatorname{vec}", t("flattening into a vector of 192 numbers", "192개의 수로 펼친 벡터")],
                ["W_p, b_p", t("patch projection to width 64", "width 64로의 patch projection")],
                ["x_{\\text{cls}}", t("new term: learned class token whose final state summarises the image", "새로 추가된 항. 학습되는 class token. 최종 상태가 이미지를 요약한다")],
                ["E_{\\text{pos}}", t("learned position embeddings for the 17 positions", "17개 위치의 학습되는 position embedding")],
            ]}/>
            <T en={<p>
                The sequence then passes through the same pre-LN blocks as on the transformer page, except that attention is not
                masked, since every patch may attend to every other one. The image encoder here has three blocks of width 64 and
                166,912 parameters.
            </p>} ko={<p>
                이후 sequence는 transformer 페이지와 같은 pre-LN block을 지난다. 다만 모든 patch가 다른 모든 patch를 참조할 수 있으므로 attention에
                mask를 두지 않는다. 여기서 image encoder는 width가 64인 block 세 개로 이루어지며 파라미터는 166,912개이다.
            </p>}/>

            <h2>{t("Contrastive Pretraining (CLIP)", "Contrastive pretraining(CLIP)")}</h2>
            <T en={<p>
                CLIP trains an image encoder and a text encoder together so that an image and its caption map to nearby unit vectors
                (Radford et al., 2021). For a batch of <M x="B"/> pairs, the model must identify the caption of each image among
                the <M x="B"/> captions and the image of each caption among the <M x="B"/> images. The loss is the symmetric InfoNCE
                objective (van den Oord et al., 2018):
            </p>} ko={<p>
                CLIP은 image encoder와 text encoder를 함께 학습하여, 이미지와 그 caption이 가까운 단위 벡터에 대응하게 한다(Radford et al., 2021).{" "}
                <M x="B"/>개의 쌍으로 이루어진 batch에서, 각 이미지에 맞는 caption을 <M x="B"/>개의 caption 중에서 고르고 각 caption에 맞는
                이미지를 <M x="B"/>개의 이미지 중에서 고르도록 학습한다. Loss는 대칭 InfoNCE 목적 함수이다(van den Oord et al., 2018).
            </p>}/>
            <Equation x="\mathcal{L} = -\frac{1}{2B} \sum_{i=1}^{B} \left[ \log \frac{e^{s\, u_i^{\top} v_i}}{\sum_{j} e^{s\, u_i^{\top} v_j}} + \log \frac{e^{s\, u_i^{\top} v_i}}{\sum_{j} e^{s\, u_j^{\top} v_i}} \right]" terms={[
                ["u_i", t("new term: unit embedding of image i, the projected class token", "새로 추가된 항. 이미지 i의 단위 embedding. class token을 projection한 것")],
                ["v_j", t("new term: unit embedding of caption j, the projected state of its end token", "새로 추가된 항. caption j의 단위 embedding. end token의 상태를 projection한 것")],
                ["s", t("learned inverse temperature, 32.4 after training", "학습되는 inverse temperature. 학습 후 32.4")],
                ["B", t("batch size, 256", "batch size. 256")],
            ]}/>
            <T en={<p>
                The text encoder is a causal transformer of two blocks (108,480 parameters) that reads the caption followed by an end
                token. After training, any set of captions acts as a classifier. The image is assigned to the caption with the
                highest similarity without further training, which is called zero-shot classification. In this dataset two scenes can
                share a caption, so pairs with identical captions are both counted as correct in the targets. SigLIP replaces the
                softmax over the batch with an independent sigmoid for every pair (Zhai et al., 2023), which removes the
                normalisation across the batch.
            </p>} ko={<p>
                Text encoder는 block 두 개로 이루어진 causal transformer(파라미터 108,480개)이며, caption 뒤에 end token을 붙여 읽는다. 학습이
                끝나면 어떤 caption 집합이든 classifier로 쓸 수 있다. 추가 학습 없이 similarity가 가장 높은 caption을 고르는 방식이며, 이를 zero-shot
                classification이라 한다. 이 데이터에서는 두 장면의 caption이 같을 수 있으므로, caption이 같은 쌍은 target에서 모두 정답으로 센다. SigLIP은
                batch에 대한 softmax 대신 쌍마다 독립적인 sigmoid를 써서(Zhai et al., 2023) batch 전체에 걸친 normalization을 없앤다.
            </p>}/>

            <h2>{t("Demo: CLIP", "Demo: CLIP")}</h2>
            <T en={<p>
                Edit the scene below. The candidate captions use the same words as the true caption in a different composition:
                colours or shapes exchanged between the first two objects, or the objects moved to each other's cells.
            </p>} ko={<p>
                아래에서 장면을 바꿀 수 있다. 후보 caption은 정답과 같은 단어를 쓰지만 composition이 다르다. 처음 두 물체의 색이나 도형을 서로 바꾸거나, 두 물체의 칸을 맞바꾼 것이다.
            </p>}/>
            <VlmLab part="clip"/>

            <h2>{t("Results: Compositional Understanding", "결과: Compositional understanding")}</h2>
            <T en={<p>
                CLIP was trained for 4,000 steps on 60,000 rendered scenes. Large CLIP models often fail to distinguish a caption
                from one that composes the same words differently, and Yuksekgonul et al. (2023) attribute this to the retrieval
                objective. Retrieval in web data rarely requires word order, so a model that treats captions as bags of words can
                still reach a low loss. To test this mechanism, a second model was trained on batches in which no two captions
                contain the same multiset of words, so that no batch contains a hard negative that differs from the positive only in
                composition. Table 1 reports both models on 300 new scenes of two objects with different colours and shapes.
            </p>} ko={<p>
                CLIP은 렌더링한 장면 60,000개로 4,000 step 학습했다. 큰 CLIP 모델은 같은 단어를 다르게 조합한 caption을 구별하지 못하는 경우가 많다. Yuksekgonul
                et al.(2023)은 그 원인을 retrieval 목적 함수에서 찾는다. 웹 데이터의 retrieval에서는 단어 순서가 필요한 경우가 드물어서, caption을 bag of
                words로 다루는 모델도 loss를 낮출 수 있다는 것이다. 이 가설을 확인하기 위해 두 번째 모델은 같은 단어 multiset을 가진 caption이 한 batch에 두 번 들어가지
                않게 학습했다. 이 경우 composition만 다른 hard negative가 학습 중에 한 번도 나오지 않는다. 표 1은 색과 도형이 서로 다른 두 물체로 이루어진 새 장면
                300개에서 두 모델을 비교한 것이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Fraction of scenes in which the true caption scores above the hard negative", "표 1. 정답 caption의 score가 hard negative보다 높은 장면의 비율")}</caption>
                <thead><tr><th>{t("training batches", "학습 batch")}</th><th>{t("colours swapped", "색 교환")}</th><th>{t("shapes swapped", "도형 교환")}</th><th>{t("cells swapped", "칸 교환")}</th><th>{t("retrieval top-1 of 100", "100개 중 top-1 retrieval")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("random", "무작위")}</th><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td></tr>
                    <tr><th>{t("no hard negatives", "hard negative 없음")}</th><td>1.000</td><td>0.997</td><td>1.000</td><td>1.000</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Both models distinguish the compositions, so removing hard negatives does not by itself produce the failure here. In
                this dataset every caption appears as the positive of its own image, and the images of swapped scenes differ, so the
                text encoder must give the two captions different embeddings even if they never occur in the same batch. The failure
                of large models therefore depends on properties of web data that this experiment does not reproduce, such as captions
                that mention only some objects.
            </p>} ko={<p>
                두 모델 모두 composition을 올바르게 구별하므로, 이 데이터에서는 hard negative를 빼는 것만으로는 실패가 생기지 않는다. 모든 caption이 해당 이미지의
                positive로 나오고, 교환한 장면의 이미지는 서로 다르다. 따라서 두 caption이 같은 batch에 함께 나오지 않더라도 text encoder는 둘에 다른 embedding을
                주어야 한다. 즉 큰 모델의 실패는 이 실험이 재현하지 않는 웹 데이터의 성질에서 비롯된다. 예를 들어 실제 caption은 이미지에 있는 물체 중 일부만 언급한다.
            </p>}/>

            <h2>{t("Connecting a Language Model", "Language model 연결")}</h2>
            <T en={<p>
                A single embedding per image suffices for retrieval but not for generating answers. LLaVA keeps the patch outputs of
                a frozen CLIP image encoder, maps them with a small projector into the word embedding space of a language model, and
                places them in front of the text (Liu et al., 2023). The model on this page follows this design with a two-layer
                projector, as in LLaVA-1.5:
            </p>} ko={<p>
                이미지당 embedding 하나는 retrieval에는 충분하지만 답을 생성하기에는 부족하다. LLaVA는 frozen CLIP image encoder의 patch 출력을 작은
                projector로 language model의 word embedding space에 대응시켜 글 앞에 놓는다(Liu et al., 2023). 이 페이지의 모델도 이 구조를 따르며,
                LLaVA-1.5처럼 two-layer projector를 쓴다.
            </p>}/>
            <Equation x="h_i = W_2 \operatorname{ReLU}\!\big( W_1 \operatorname{LN}(z_i^{(L)}) + b_1 \big) + b_2, \qquad \text{input} = [\, h_1, \dots, h_{16},\; e(w_1), \dots, e(w_m),\; e(?) \,]" terms={[
                ["z_i^{(L)}", t("state of patch i after the last block of the frozen image encoder", "frozen image encoder의 마지막 block 이후 patch i의 상태")],
                ["\\operatorname{LN}", t("final layer normalisation of the image encoder", "image encoder의 마지막 layer normalization")],
                ["W_1, b_1, W_2, b_2", t("new term: projector from width 64 to the decoder width 96 (15,552 parameters)", "새로 추가된 항. width 64를 decoder의 width 96으로 바꾸는 projector(파라미터 15,552개)")],
                ["h_i", t("new term: image token i", "새로 추가된 항. i번째 image token")],
                ["e(w)", t("token embedding of word w; w_1 … w_m is the question", "단어 w의 token embedding. w_1 … w_m은 질문")],
            ]}/>
            <T en={<p>
                A causal decoder of three blocks reads this sequence and generates the answer word by word until it emits an end token. Only the
                answer tokens enter the loss, and the image encoder is not updated. Other designs connect the modalities differently. Flamingo
                inserts cross-attention layers into a frozen language model (Alayrac et al., 2022), and BLIP-2 compresses the image into a few
                query tokens with a separate transformer (Li et al., 2023).
            </p>} ko={<p>
                Block 세 개로 이루어진 causal decoder가 이 sequence를 읽고, end token을 생성할 때까지 답을 한 단어씩 생성한다. Loss에는 답의 token만 들어가고
                image encoder는 갱신하지 않는다. 두 modality를 다르게 연결하는 구조도 있다. Flamingo는 frozen language model 사이에
                cross-attention layer를 끼워 넣고(Alayrac et al., 2022), BLIP-2는 별도의 transformer로 이미지를 소수의 query token으로
                압축한다(Li et al., 2023).
            </p>}/>

            <Algorithm code={`def answer(image, question):
    Z ← patch outputs of the frozen CLIP image encoder   # 1
    H ← W₂ ReLU(W₁ LayerNorm(Z) + b₁) + b₂               # 2
    tokens ← question followed by "?"
    repeat:
        X ← [H; embeddings of tokens] + positions
        w ← most probable next word of decoder(X)        # 3
        append w to tokens
    until w = <end>                                      # 4`} steps={[
                {
                    en: "The class token is discarded, and one vector per patch remains.",
                    ko: "Class token은 버리고 patch마다 벡터 하나를 쓴다.",
                },
                {
                    en: "The projector maps the patch vectors to the embedding dimension of the decoder. It is computed once per image.",
                    ko: "Projector는 patch 벡터를 decoder의 embedding 차원으로 옮긴다. 이미지마다 한 번만 계산한다.",
                },
                {
                    en: "The decoder attends to the image tokens and to all previous words.",
                    ko: "Decoder는 image token과 앞의 모든 단어에 attention을 적용한다.",
                },
                {
                    en: "Decoding is greedy and stops at the end token.",
                    ko: "Greedy decoding을 쓰며 end token에서 멈춘다.",
                },
            ]}/>

            <h2>{t("Demo: Questions and Answers", "Demo: 질문과 답")}</h2>
            <T en={<p>
                The decoder (363,011 parameters including the projector) was trained for 6,000 steps on another 60,000 scenes, each with one
                random question. The questions listed are all those with a unique answer for the current scene.
            </p>} ko={<p>
                Decoder(projector를 포함해 파라미터 363,011개)는 다른 장면 60,000개로 6,000 step 학습했으며, 장면마다 질문 하나를 무작위로
                골랐다. 아래에 나열된 질문은 현재 장면에서 답이 하나로 정해지는 질문 전부이다.
            </p>}/>
            <VlmLab part="vlm"/>

            <h2>{t("Results: Answers", "결과: 답")}</h2>
            <T en={<p>
                Table 2 gives the fraction of exactly correct answers on new scenes, 300 of one to three objects and 100 of four objects. Scenes
                of four objects never occur in training.
            </p>} ko={<p>
                표 2는 새 장면에서 답이 정확히 맞은 비율이다. 물체가 1~3개인 장면 300개와 4개인 장면 100개를 썼다. 물체가 4개인 장면은 학습에
                한 번도 나오지 않는다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Exact-match accuracy of the vision-language model", "표 2. Vision-language model의 exact-match accuracy")}</caption>
                <thead><tr><th>{t("question", "질문")}</th><th>{t("1–3 objects", "물체 1~3개")}</th><th>{t("4 objects", "물체 4개")}</th></tr></thead>
                <tbody>
                    <tr><th>describe the image</th><td>0.977</td><td>0.000</td></tr>
                    <tr><th>how many objects are there</th><td>1.000</td><td>0.000</td></tr>
                    <tr><th>what color is the …</th><td>1.000</td><td>0.994</td></tr>
                    <tr><th>what is at the …</th><td>0.998</td><td>0.983</td></tr>
                    <tr><th>where is the …</th><td>0.995</td><td>0.951</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Questions about one object transfer to scenes of four objects with little loss, because the attention of the answer
                concentrates on the patches of that object, as Figure 2 shows. Questions about the whole scene fail completely. The
                model never produced the word “four” or a caption of four objects in training, and it ends every description after
                three objects. The output of the image encoder represents the fourth object, as the questions about one object show,
                but the decoder has not learned to generate it.
            </p>} ko={<p>
                물체 하나에 대한 질문은 물체가 4개인 장면에서도 정확도가 거의 떨어지지 않는다. 그림 2에서 보듯 답의 attention이 해당 물체의 patch에 집중되기 때문이다. 반면 장면
                전체에 대한 질문은 모두 틀린다. 모델은 학습에서 “four”라는 단어나 물체 네 개를 적은 caption을 생성한 적이 없으며, 모든 설명을 물체 세 개까지만 생성한다. 물체 하나에
                대한 질문의 결과로 보아 image encoder의 출력에는 네 번째 물체가 나타나 있지만, decoder는 그것을 답으로 생성하도록 학습되지 않았다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                Real images are far more varied than these scenes, and real VLMs generate statements about objects that are not
                present, known as object hallucination (Li et al., 2023). The number of image tokens grows with resolution, which
                raises the cost of attention, so models crop, tile or compress high-resolution images. Finally, this model answers in
                a fixed vocabulary and does not act. The next page connects the same kind of model to the actions of a robot.
            </p>} ko={<p>
                실제 이미지는 이 장면보다 훨씬 다양하며, 실제 VLM은 이미지에 없는 물체에 대한 문장을 생성하기도 한다. 이를 object hallucination이라 한다(Li et al.,
                2023). Image token의 수는 해상도에 따라 늘어나 attention 비용을 키우므로, 고해상도 이미지는 자르거나 나누거나 압축한다. 마지막으로 이 모델은 정해진 단어로만
                답하고 행동하지 않는다. 다음 페이지에서는 같은 종류의 모델을 로봇의 행동에 연결한다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/multimodal/clip.py", code: clip}, {path: "python/ai/multimodal/vlm.py", code: vlm},
                {path: "document/src/engine/vlm.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>A. Dosovitskiy et al., <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, 2020.</li>
                <li>A. Radford et al., <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, 2021.</li>
                <li>A. van den Oord, Y. Li, O. Vinyals, <a href="https://arxiv.org/abs/1807.03748">Representation Learning with Contrastive Predictive Coding</a>, 2018.</li>
                <li>X. Zhai et al., <a href="https://arxiv.org/abs/2303.15343">Sigmoid Loss for Language Image Pre-Training</a>, 2023.</li>
                <li>M. Yuksekgonul et al., <a href="https://arxiv.org/abs/2210.01936">When and Why Vision-Language Models Behave like Bags-of-Words, and What to Do About It?</a>, 2023.</li>
                <li>H. Liu et al., <a href="https://arxiv.org/abs/2304.08485">Visual Instruction Tuning</a>, 2023.</li>
                <li>H. Liu et al., <a href="https://arxiv.org/abs/2310.03744">Improved Baselines with Visual Instruction Tuning</a>, 2023.</li>
                <li>J.-B. Alayrac et al., <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, 2022.</li>
                <li>J. Li et al., <a href="https://arxiv.org/abs/2301.12597">BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models</a>, 2023.</li>
                <li>Y. Li et al., <a href="https://arxiv.org/abs/2305.10355">Evaluating Object Hallucination in Large Vision-Language Models</a>, 2023.</li>
            </ul>
        </>
    )
}

export default Vlm
