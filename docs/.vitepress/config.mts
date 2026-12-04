import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'tiny-llm',
  description: '从零训练迷你语言模型的技术文档',
  base: '/tiny-llm/',
  markdown: {
    anchor: {
      // 沿用仓库 Markdown 已有的章节锚点，站内链接和 GitHub 共用同一写法。
      slugify: (heading) => heading.trim().toLowerCase().replace(/[^\p{L}\p{M}\p{N} _-]/gu, '').replace(/ /g, '-'),
    },
  },
  themeConfig: {
    nav: [
      { text: '快速开始', link: '/guide/getting-started' },
      { text: '实现', link: '/guide/architecture' },
      { text: '实验', link: '/guide/evaluation' },
      { text: '文档索引', link: '/README' },
    ],
    sidebar: [
      {
        text: '运行与开发',
        items: [
          { text: '快速开始', link: '/guide/getting-started' },
          { text: '从数据到训练', link: '/guide/training' },
          { text: '继续开发', link: '/DEVELOPING' },
          { text: '维护与发布文档', link: '/guide/publishing' },
        ],
      },
      {
        text: '系统实现',
        items: [
          { text: '模型与数据流', link: '/guide/architecture' },
          { text: '推理与交互界面', link: '/guide/inference' },
          { text: '数据集说明', link: '/report/data' },
          { text: '参数量与训练设置', link: '/report/model' },
        ],
      },
      {
        text: '评测与答辩',
        items: [
          { text: '指标与结论', link: '/guide/evaluation' },
          { text: '完整实验报告', link: '/report/experiments' },
          { text: '从头复现记录', link: '/report/reproduction' },
          { text: '答辩演示', link: '/defense/demo' },
          { text: '答辩问答', link: '/defense/qa' },
        ],
      },
    ],
    socialLinks: [{ icon: 'github', link: 'https://github.com/CSIntro04/tiny-llm' }],
    search: {
      provider: 'local',
      options: {
        miniSearch: {
          options: {
            tokenize: (value) => {
              // 构建和浏览器查询使用同一种分词，能命中连续中文里的词语。
              const words = new Intl.Segmenter('zh-CN', { granularity: 'word' }).segment(value)
              return Array.from(words).filter((word) => word.isWordLike).map((word) => word.segment)
            },
          },
        },
        translations: {
          button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
          modal: {
            displayDetails: '显示详细结果',
            resetButtonTitle: '清除搜索',
            backButtonTitle: '返回',
            noResultsText: '没有找到结果',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' },
          },
        },
      },
    },
    outline: { label: '本页目录', level: [2, 3] },
    docFooter: { prev: '上一篇', next: '下一篇' },
    sidebarMenuLabel: '文档目录',
    returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '外观',
  },
})
