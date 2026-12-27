import {defineConfig} from "vite"

export default defineConfig(({mode}) => ({
    base: mode === "production" ? "/ai_basic/" : "/",
    esbuild: {jsx: "automatic"},
    // 페이지가 저장소의 python 소스를 ?raw로 읽어 그대로 보여 준다.
    server: {port: 7004, fs: {allow: [".."]}},
}))
