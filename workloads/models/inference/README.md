# Models served by this environment

One YAML file per model, deployed into the `inference` namespace. Write them with
`./platformctl new-model <model> --deploy`, or copy `../TEMPLATE.yaml.example`.
See [../README.md](../README.md).

Keep this file. It keeps the directory in git when no model is deployed: Argo CD's
`models-inference` application reads this directory and reports "app path does not
exist" without it. Argo CD ignores the file itself (it reads `.yaml`, `.yml` and
`.json` only).
