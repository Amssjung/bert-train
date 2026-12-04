export function scoreLabels(truth: string[], predicted: string[], labels: string[]) {
  const correct = truth.filter((label, index) => label === predicted[index]).length
  const f1s = labels
    .filter((label) => truth.includes(label) || predicted.includes(label))
    .map((label) => {
      let tp = 0
      let fp = 0
      let fn = 0
      truth.forEach((actual, index) => {
        const guess = predicted[index]
        if (actual === label && guess === label) tp += 1
        else if (guess === label) fp += 1
        else if (actual === label) fn += 1
      })
      return tp === 0 ? 0 : (2 * tp) / (2 * tp + fp + fn)
    })
  return {
    accuracy: truth.length ? correct / truth.length : 0,
    macroF1: f1s.length ? f1s.reduce((sum, value) => sum + value, 0) / f1s.length : 0,
  }
}
