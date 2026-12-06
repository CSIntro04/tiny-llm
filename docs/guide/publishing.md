# 维护与发布技术文档

VitePress 从 `docs/` 构建静态文档。Python 项目的环境文件与 React 演示前端的依赖各自维护。维护文档只需要 Node.js 22 和 pnpm 10.33.2。

## 本地构建

在仓库根目录执行以下命令。pnpm 版本由根目录的 `package.json` 固定，依赖版本由 `pnpm-lock.yaml` 固定。

```bash
pnpm install --frozen-lockfile
pnpm docs:dev
pnpm docs:build
pnpm docs:preview
```

打开终端显示的地址，路径包含 `/tiny-llm/`。开发服务用于编辑，生产预览用于检查实际构建结果。站点导航在 `docs/.vitepress/config.mts` 中，更新文章时同步维护 [文档索引](../README.md) 和相关入口。相对路径用于站内文档与图片，源码和归档文件使用 GitHub 链接。

## GitHub Pages

课程组仓库 `CSIntro04/tiny-llm` 的 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。文档工作流会检查相关 PR，在文档变更进入 `main` 后部署，也可在 **Actions → 文档站** 手动运行。

构建使用 `pnpm install --frozen-lockfile` 和 `pnpm docs:build`，Pages 只接收 `docs/.vitepress/dist`。发布后在工作流的 `github-pages` 环境查看站点 URL，并检查首页、深层页面、搜索和图片。公开入口预期为 [课程组文档站](https://csintro04.github.io/tiny-llm/)。

页面返回 404 时，先查看部署作业是否成功，再核对公开仓库、部署来源和 VitePress 的 `base: '/tiny-llm/'`。JavaScript 或 CSS 加载失败时，检查请求是否带上这个前缀。模型 checkpoint 与 FastAPI 服务仍由本地演示环境管理。

[VitePress 官方部署指南](https://vitepress.dev/guide/deploy) · [GitHub Pages 工作流文档](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
