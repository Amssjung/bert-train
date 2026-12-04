import Papa from 'papaparse'

export type Table = { columns: string[]; rows: Record<string, string>[] }

export async function readText(file: File) {
  const buffer = await file.arrayBuffer()
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(buffer).replace(/^\uFEFF/, '')
  } catch {
    // Excel 在中文 Windows 上默认把 CSV 存成 GBK
    return new TextDecoder('gbk').decode(buffer)
  }
}

export function parseCsv(content: string): Table {
  const parsed = Papa.parse<Record<string, string>>(content, { header: true, skipEmptyLines: 'greedy' })
  const columns = (parsed.meta.fields ?? []).filter(Boolean)
  return { columns, rows: parsed.data }
}

export function parseLines(content: string): Table {
  const rows = content
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((text) => ({ text }))
  return { columns: ['text'], rows }
}

/**
 * 文本列：叫 text / 文本 的列，否则第一列
 * 标注列：名字像 label / 标签 的列，或者取值全都是已知类别的列
 */
export function detectColumns(table: Table, labels: string[]) {
  const { columns, rows } = table
  const textColumn = columns.find((name) => /^(text|文本|内容|content)$/i.test(name.trim())) ?? columns[0]
  const known = new Set(labels)
  const looksLikeLabels = (name: string) => {
    const values = rows.map((row) => (row[name] ?? '').trim()).filter(Boolean)
    return values.length > 0 && values.every((value) => known.has(value))
  }
  const labelColumn =
    columns.find((name) => name !== textColumn && /label|标签|类别/i.test(name) && looksLikeLabels(name)) ??
    columns.find((name) => name !== textColumn && looksLikeLabels(name))
  return { textColumn, labelColumn }
}

export function downloadCsv(filename: string, rows: Record<string, string | number>[]) {
  const content = '\uFEFF' + Papa.unparse(rows)
  const url = URL.createObjectURL(new Blob([content], { type: 'text/csv;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
