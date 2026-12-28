import {ReactNode} from "react"
import {Link} from "react-router-dom"
import {useLang} from "../i18n"
import {PAGES} from "../registry"
import {useTo} from "./Shell"

// 본문에서 다른 페이지로 가는 링크. 글자를 정하지 않으면 페이지 제목을 쓴다.
export const PageLink = ({slug, children}: {slug: string; children?: ReactNode}) => {
    const lang = useLang()
    const to = useTo()
    const page = PAGES.find((p) => p.slug === slug)
    if (!page) return <>{children ?? slug}</>
    return <Link to={to(`/algo/${slug}`)}>{children ?? page.title[lang]}</Link>
}
