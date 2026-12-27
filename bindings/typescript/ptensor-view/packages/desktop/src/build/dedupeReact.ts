// `@ptensor/tensor-view` is linked with `file:`, so it keeps its own
// node_modules with its own React. Left alone, the bundle (and `bun test`)
// would contain two React copies and every hook inside TensorViewer would
// throw "invalid hook call". This plugin pins every react/react-dom specifier
// to the copy installed in this app.

import type { BunPlugin } from 'bun';

const REACT_SPECIFIER = /^react(-dom)?(\/.*)?$/;

export const dedupeReact: BunPlugin = {
    name: 'dedupe-react',
    setup(build) {
        build.onResolve({ filter: REACT_SPECIFIER }, (args) => ({
            path: Bun.resolveSync(args.path, import.meta.dir),
        }));
    },
};
