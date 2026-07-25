{{- define "cortexiq.fullname" -}}
{{- printf "%s" .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "cortexiq.labels" -}}
app.kubernetes.io/name: cortexiq-enterprise
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end -}}

{{- define "cortexiq.selectorLabels" -}}
app.kubernetes.io/name: cortexiq-enterprise
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
