import {Suspense, useEffect, useState} from "react"
import {Link, Route, Routes, useLocation, useParams} from "react-router-dom"
import {useLang, useTr} from "./i18n"
import {PageInfo, PAGES, PLANNED} from "./registry"

const REPO = "https://github.com/robotics-study/ai_basic"
const SITE = "AI · Study"

const useTitle = (title: string, description: string) => {
    const lang = useLang()
    useEffect(() => {
        document.title = title
        document.documentElement.lang = lang
        document.querySelector('meta[name="description"]')?.setAttribute("content", description)
    }, [title, description, lang])
}

const Header = () => {
    const lang = useLang()
    const {pathname} = useLocation()
    const t = useTr()
    return (
        <header>
            <Link to={{pathname: "/", search: lang === "ko" ? "?lang=ko" : ""}} className="brand">AI<span> study</span></Link>
            <nav>
                <a href={`https://robotics-study.github.io/reinforce_learning_basic/${lang === "ko" ? "?lang=ko" : ""}`}>{t("RL notes", "강화학습 노트")}</a>
                <a href={REPO}>GitHub</a>
                <Link to={{pathname, search: lang === "ko" ? "" : "?lang=ko"}}>{lang === "ko" ? "English" : "한국어"}</Link>
            </nav>
        </header>
    )
}

const Home = () => {
    const t = useTr()
    const lang = useLang()
    const intro = t(
        "Study notes on neural network architectures. Each page gives the formulation and analysis of one model, together with a 3D visualisation computed in the browser from trained parameters.",
        "신경망 구조에 대한 학습 노트. 각 페이지는 모델 하나의 정식화와 분석을 다루며, 학습된 파라미터로 브라우저에서 계산한 3D 시각화를 포함한다.")
    useTitle(SITE, intro)
    return (
        <main className="home">
            <h1>AI study</h1>
            <p className="lead">{intro}</p>
            <ol className="cards">
                {PAGES.map((p, i) => (
                    <li key={p.slug}><Link to={{pathname: `/algo/${p.slug}`, search: lang === "ko" ? "?lang=ko" : ""}}>
                        <small>{i + 1}</small><h2>{p.title[lang]}</h2><p>{p.blurb[lang]}</p>
                    </Link></li>
                ))}
                {PLANNED.map((p, i) => (
                    <li key={p.en} className="planned"><small>{PAGES.length + i + 1}</small><h2>{p[lang]}</h2>
                        <p>{t("In preparation", "준비 중")}</p></li>
                ))}
            </ol>
        </main>
    )
}

const Toc = ({page}: {page: PageInfo}) => {
    const lang = useLang()
    const t = useTr()
    const [heads, setHeads] = useState<string[]>([])
    // 본문은 나중에 도착하므로 렌더된 제목을 지켜보다가 읽는다.
    useEffect(() => {
        const article = document.querySelector("article")
        if (!article) return
        const read = () => {
            const found = [...article.querySelectorAll("h2")]
            found.forEach((h, i) => {
                h.id = `s${i + 1}`
            })
            const names = found.map((h) => h.textContent ?? "")
            setHeads((old) => (old.join("\n") === names.join("\n") ? old : names))
        }
        const watch = new MutationObserver(read)
        watch.observe(article, {childList: true, subtree: true})
        read()
        return () => watch.disconnect()
    }, [page, lang])
    return (
        <aside>
            {PAGES.map((p) => (
                <Link key={p.slug} aria-current={p === page ? "page" : undefined}
                      to={{pathname: `/algo/${p.slug}`, search: lang === "ko" ? "?lang=ko" : ""}}>{p.title[lang]}</Link>
            ))}
            <hr/>
            <small>{t("On this page", "이 페이지")}</small>
            {heads.map((h, i) => <a key={h} className="sub" href={`#s${i + 1}`}>{h}</a>)}
        </aside>
    )
}

const Article = () => {
    const {slug} = useParams()
    const lang = useLang()
    const t = useTr()
    const at = PAGES.findIndex((p) => p.slug === slug)
    const page: PageInfo | undefined = PAGES[at]
    useTitle(page ? `${page.title[lang]} · ${SITE}` : SITE, page?.blurb[lang] ?? "")
    useEffect(() => window.scrollTo(0, 0), [slug])
    if (!page) return <main className="home"><h1>{t("Page not found", "페이지를 찾을 수 없습니다")}</h1><Link to="/">AI study</Link></main>
    const Body = page.body
    const search = lang === "ko" ? "?lang=ko" : ""
    return (
        <div className="layout">
            <Toc page={page}/>
            <main>
                <article>
                    <h1>{page.title[lang]}</h1>
                    <Suspense fallback={<p className="notice">…</p>}><Body key={page.slug}/></Suspense>
                </article>
                <nav className="around">
                    {PAGES[at - 1] && <Link to={{pathname: `/algo/${PAGES[at - 1].slug}`, search}}>← {PAGES[at - 1].title[lang]}</Link>}
                    {PAGES[at + 1] && <Link className="next" to={{pathname: `/algo/${PAGES[at + 1].slug}`, search}}>{PAGES[at + 1].title[lang]} →</Link>}
                </nav>
            </main>
        </div>
    )
}

const App = () => (
    <>
        <Header/>
        <Routes>
            <Route path="/" element={<Home/>}/>
            <Route path="/algo/:slug" element={<Article/>}/>
            <Route path="*" element={<Article/>}/>
        </Routes>
    </>
)

export default App
