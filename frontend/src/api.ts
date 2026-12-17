export const API = "/api/v1";

export async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(API + path, options);
  } catch {
    throw new Error(
      "Cannot reach AutoForge. Check that the local API is running.",
    );
  }
  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const body = await response.json();
      message =
        typeof body.detail === "string"
          ? body.detail
          : JSON.stringify(body.detail);
    } catch {
      /* retain status */
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}

export function post<T>(path: string, body: unknown) {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export const modelName = (name: string) =>
  ({
    linear: "Linear model",
    random_forest: "Random forest",
    extra_trees: "Extra trees",
    gradient_boosting: "Gradient boosting",
    baseline: "Dummy baseline",
  })[name] || name;
export const statusName = (name: string) =>
  name === "colab_ready"
    ? "Ready to retry"
    : name === "colab_running" ? "Colab active"
    : name.charAt(0).toUpperCase() + name.slice(1);
export const number = (value: number | null | undefined, digits = 3) =>
  value == null
    ? "—"
    : value.toLocaleString(undefined, { maximumFractionDigits: digits });
export const date = (value: string) =>
  new Date(value).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
  });
