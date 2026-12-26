// Small fetch/XHR wrapper around the PPE compliance backend.

async function parseResponse(response) {
  let body = null
  const text = await response.text()
  if (text) {
    try {
      body = JSON.parse(text)
    } catch {
      body = { detail: text }
    }
  }
  if (!response.ok) {
    let detail = body && body.detail
    if (Array.isArray(detail)) {
      detail = detail.map((item) => item.msg || JSON.stringify(item)).join('; ')
    }
    if (!detail) detail = `Request failed (HTTP ${response.status})`
    const error = new Error(detail)
    error.status = response.status
    throw error
  }
  return body
}

export async function apiGet(path) {
  const response = await fetch(path, { headers: { Accept: 'application/json' } })
  return parseResponse(response)
}

export async function apiRequest(path, method = 'GET', payload) {
  const response = await fetch(path, {
    method,
    headers:
      payload === undefined
        ? { Accept: 'application/json' }
        : { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: payload === undefined ? undefined : JSON.stringify(payload),
  })
  return parseResponse(response)
}

export const apiSend = (path, method, payload) => apiRequest(path, method, payload)
export const apiPost = (path, payload) => apiRequest(path, 'POST', payload)
export const apiPut = (path, payload) => apiRequest(path, 'PUT', payload)
export const apiPatch = (path, payload) => apiRequest(path, 'PATCH', payload)
export const apiDelete = (path) => apiRequest(path, 'DELETE')

export function uploadVideo(file, onProgress, sopSection) {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    form.append('file', file)
    if (sopSection) form.append('sop_section', sopSection)
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/videos/upload')
    xhr.responseType = 'text'
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100))
      }
    }
    xhr.onload = () => {
      let body = null
      try {
        body = xhr.responseText ? JSON.parse(xhr.responseText) : null
      } catch {
        body = { detail: xhr.responseText }
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body)
      } else {
        let detail = body && body.detail
        if (Array.isArray(detail)) detail = detail.map((i) => i.msg || JSON.stringify(i)).join('; ')
        reject(new Error(detail || `Upload failed (HTTP ${xhr.status})`))
      }
    }
    xhr.onerror = () => reject(new Error('Upload failed: network error'))
    xhr.onabort = () => reject(new Error('Upload was cancelled'))
    xhr.send(form)
  })
}