import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
import {PageLink} from "../../ui/PageLink"
import PageTable from "../../ui/PageTable"

const Generative = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A generative model represents the distribution of the data and produces new samples from it. The recurrent networks and the transformer of the previous sections do this for text, where the next token has a finite number of values and a softmax gives their probabilities. Images, robot actions and trajectories are vectors of real numbers.
                For them, a network cannot list all values. This section treats three constructions that start from a Gaussian variable and transform it into data.
            </p>} ko={<p>
                Generative model은 데이터의 분포를 표현하고 그 분포에서 새 sample을 생성한다. 앞 절의 recurrent network와 transformer는 텍스트에 대해 이를 수행한다. 텍스트에서는 다음 token의 값이 유한하므로 softmax로 확률을 구할 수 있다. 이미지, 로봇 action, trajectory는 실수 벡터이므로 모든 값을 나열할 수 없다. 이
                절에서는 Gaussian 변수를 데이터로 변환하는 세 가지 방법을 다룬다.
            </p>}/>

            <h2>{t("Samples from Gaussian Noise", "Gaussian noise에서 얻는 sample")}</h2>
            <Equation x="\boldsymbol{z} \sim \mathcal{N}(\boldsymbol{0}, I), \qquad \boldsymbol{x} = G_\theta(\boldsymbol{z}), \qquad \max_\theta \; \mathbb{E}_{\boldsymbol{x} \sim p_{\mathrm{data}}}\big[ \log p_\theta(\boldsymbol{x}) \big]" terms={[
                ["\\boldsymbol{z}", t("Gaussian noise", "Gaussian noise")],
                ["G_\\theta", t("transformation given by the network, possibly with additional noise in several steps", "network가 정하는 변환. 여러 step에서 noise를 더할 수도 있다")],
                ["\\boldsymbol{x}", t("data point or generated sample", "데이터 또는 생성한 sample")],
                ["p_\\theta", t("density of the generated samples", "생성한 sample의 density")],
                ["p_{\\mathrm{data}}", t("density of the data", "데이터의 density")],
            ]}/>
            <T en={<p>
                Sampling is easy in this form, while the density <M x="p_\theta(\boldsymbol{x})"/> requires an integral over all <M x="\boldsymbol{z}"/> that lead to <M x="\boldsymbol{x}"/>. The three methods differ in how they avoid the integral. A <PageLink slug="vae">variational autoencoder</PageLink> decodes{" "}
                <M x="\boldsymbol{z}"/> in one step and maximizes a lower bound of the log-likelihood. A <PageLink slug="diffusion">diffusion model</PageLink> adds noise to the data in many small steps and learns to reverse them. <PageLink slug="flow-matching">Flow matching</PageLink> learns the velocity of a
                deterministic transport. In the last two cases the training reduces to a regression with the squared error.
            </p>} ko={<p>
                이 형태에서 sampling은 쉽지만, density <M x="p_\theta(\boldsymbol{x})"/>를 구하려면 <M x="\boldsymbol{x}"/>로 이어지는 모든 <M x="\boldsymbol{z}"/>에 대해 적분해야 한다. 세 방법은 이 적분을 피하는 방식이 다르다. <PageLink slug="vae">Variational autoencoder</PageLink>는 <M x="\boldsymbol{z}"/>를 한 번에
                decode하고 log-likelihood의 lower bound를 최대화한다. <PageLink slug="diffusion">Diffusion model</PageLink>은 데이터에 noise를 여러 작은 step으로 더하고 그 역과정을 학습한다. <PageLink slug="flow-matching">Flow matching</PageLink>은 결정론적인 이동의 속도를 학습한다. 뒤의 두 방법에서 학습은 squared
                error를 쓰는 regression이 된다.
            </p>}/>
            <T en={<p>
                Robot policies use the same models with the observation as a condition, because several different actions can be correct in one situation. The page on <PageLink slug="vla">vision-language-action models</PageLink> applies diffusion and flow matching to action sequences.
            </p>} ko={<p>
                같은 상황에서 서로 다른 여러 action이 옳을 수 있으므로, 로봇 policy에서도 observation을 조건으로 하여 이 모델들을 쓴다. <PageLink slug="vla">Vision-language-action model</PageLink> 페이지에서 diffusion과 flow matching을 action sequence에 적용한다.
            </p>}/>

            <PageTable section="generative" questions={{
                "vae": {en: "How is a model with unobserved variables trained when its likelihood is an intractable integral?", ko: "Likelihood가 계산할 수 없는 적분일 때 관측되지 않는 변수를 가진 모델을 어떻게 학습하는가?"},
                "diffusion": {en: "Why does a network that predicts noise suffice to sample from the data distribution?", ko: "Noise를 예측하는 network로 데이터 분포에서 sample을 생성할 수 있는 이유는 무엇인가?"},
                "flow-matching": {en: "How is a transport learned by regression, and when do few integration steps suffice?", ko: "데이터로의 이동을 regression으로 어떻게 학습하며, 언제 적은 적분 step으로 충분한가?"},
            }}/>
        </>
    )
}

export default Generative
