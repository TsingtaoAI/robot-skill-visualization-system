'use strict'
const fs = require('node:fs')
const path = require('node:path')
const {spawnSync} = require('node:child_process')
const root = path.resolve(__dirname, '..')
process.chdir(root)
const tests = [], sources = []
function visit(dir) {
  for (const item of fs.readdirSync(dir, {withFileTypes:true})) {
    const file = path.join(dir,item.name)
    if (item.isDirectory() && !item.name.startsWith('.') && !['node_modules','data'].includes(item.name)) visit(file)
    if (!item.isFile() || !/\.(cjs|js)$/.test(file)) continue
    if (/^test_/.test(item.name)) tests.push(file)
    else sources.push(file)
  }
}
for (const name of fs.readdirSync('.')) {
  if (name.startsWith('sec_') && fs.statSync(name).isDirectory()) visit(name)
  else if (/^test_.*\.cjs$/.test(name)) tests.push(name)
}
if (!tests.length || !sources.length) throw new Error('Missing tests or client scripts')
const failed = []
for (const files of [sources.sort(),tests.sort()]) {
  for (const file of files) {
    const checking = files === sources
    if (!checking) console.log('Testing',file)
    const r = spawnSync(process.execPath, checking ? ['--check',file] : [file], {stdio:'inherit', timeout:60000})
    if (r.status !== 0) failed.push(file)
  }
}
console.log('Syntax checked',sources.length,'scripts. Ran',tests.length,'test files. Failures',failed.length)
if (failed.length) { console.error(failed); process.exitCode=1 }
