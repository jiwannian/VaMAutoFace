using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using System.Net;
using MVR.FileManagementSecure;
using SimpleJSON;
using UnityEngine;
using UnityEngine.UI;

namespace VaMAutoFace
{
    public partial class PhotoFace : MVRScript
    {
        public static readonly string[] Views = { "front", "left", "right", "top", "back" };
        private static readonly string[] ViewLabels = { "正面照片", "左侧照片", "右侧照片", "头顶照片", "后面照片" };
        private readonly Dictionary<string, string> photos = new Dictionary<string, string>();
        private readonly Dictionary<string, UIDynamicButton> photoButtons = new Dictionary<string, UIDynamicButton>();
        private readonly Dictionary<string, string> previewFrames = new Dictionary<string, string>();
        private const string ApplicationVersion = Wire.ApplicationVersion;
        private string url, token, jobId, message = "就绪", error = "";
        private bool busy, cancelRequested, ready, hairOperation;
        private int calls;
        private SceneAdapter session;
        private HeadSnapshot undo;
        private JSONClass candidate;
        private JSONClass config;
        private readonly Dictionary<string, UIDynamicButton> generateButtons = new Dictionary<string, UIDynamicButton>();
        private InputField baseInput, modelInput, reasoningInput, keyInput, headerInput;
        private JSONStorableStringChooser protocol, viewChooser;
        private JSONStorableFloat sideAngle;
        private RawImage previewImage;
        private Texture2D displayedPreview;
        private Font font;
        private Stack<IEnumerator> activeStack;

        public override void Init()
        {
            try
            {
                if (containingAtom == null || containingAtom.type != "Person") throw new Exception("请将 VaMAutoFace 加载到女性 Person 的 Plugins 中");
                font = Font.CreateDynamicFontFromOSFont("Microsoft YaHei", 24);
                for (int i = 0; i < Views.Length; i++)
                {
                    string view = Views[i]; string title = ViewLabels[i];
                    photoButtons[view] = Button(title, delegate { SelectPhoto(view, title); }, false);
                }
                sideAngle = new JSONStorableFloat("侧面基准角度", 45f, 30f, 90f, true, true);
                sideAngle.isStorable = false; sideAngle.isRestorable = false;
                foreach (Text label in CreateSlider(sideAngle, false).GetComponentsInChildren<Text>(true)) Style(label);
                Button("清空照片", ClearPhotos, false);
                generateButtons[GenerationMode.Face] = Button("生成容貌", delegate { Run(Generate(GenerationMode.Face)); }, false);
                generateButtons[GenerationMode.Hair] = Button("生成发型", delegate { Run(Generate(GenerationMode.Hair)); }, false);
                Button("取消生成", Cancel, false);
                Button("应用到当前人物", delegate { Run(Apply()); }, false);
                Button("撤销应用", delegate { Run(Undo()); }, false);
                Button("保存当前预设", SavePreset, false);
                Button("载入预设", LoadPreset, false);
                Button("分项预览", delegate { Run(StagePreview()); }, false);
                Button("任务状态", ShowStatus, false);
                CreateHairManager();
                protocol = new JSONStorableStringChooser("apiProtocol", new List<string> {"OpenAI Chat", "OpenAI Responses", "Claude Messages"}, "OpenAI Chat", "API 协议");
                protocol.isStorable = false; protocol.isRestorable = false;
                foreach (Text label in CreatePopup(protocol, true).GetComponentsInChildren<Text>(true)) Style(label);
                baseInput = Input("API 地址", false, true, 65);
                baseInput.text = "https://api.openai.com/v1";
                modelInput = Input("视觉模型名称", false, true, 65);
                reasoningInput = Input("推理档位", false, true, 65);
                keyInput = Input("API Key", true, true, 65);
                headerInput = Input("自定义请求头 JSON", false, true, 100);
                headerInput.text = "{}";
                Button("保存供应商", delegate { Run(SaveProvider()); }, true);
                Button("测试图片识别", delegate { Run(TestProvider()); }, true);
                Button("重新连接辅助程序", delegate { Run(Connect(true)); }, true);
                viewChooser = new JSONStorableStringChooser("previewView", new List<string> {"正面", "左侧", "右侧", "头顶", "后面"}, "正面", "预览视角", delegate(string value) { ShowPreview(); });
                viewChooser.isStorable = false; viewChooser.isRestorable = false;
                foreach (Text label in CreatePopup(viewChooser, true).GetComponentsInChildren<Text>(true)) Style(label);
                UIDynamicTextField holder = CreateTextField(new JSONStorableString("previewHolder", ""), true);
                holder.height = 440; holder.UItext.enabled = false;
                GameObject image = new GameObject("VaMAutoFacePreview", typeof(RectTransform), typeof(RawImage));
                image.transform.SetParent(holder.transform, false);
                RectTransform rectangle = image.GetComponent<RectTransform>(); rectangle.anchorMin = new Vector2(.03f, .03f); rectangle.anchorMax = new Vector2(.97f, .97f); rectangle.offsetMin = rectangle.offsetMax = Vector2.zero;
                previewImage = image.GetComponent<RawImage>(); previewImage.color = Color.clear; previewImage.raycastTarget = false;
                // No provider fields, keys, photo paths or bridge tokens are registered as scene storables.
                RegisterAction(new JSONStorableAction("Generate", delegate { Run(Generate(GenerationMode.Face)); }));
                RegisterAction(new JSONStorableAction("GenerateFace", delegate { Run(Generate(GenerationMode.Face)); }));
                RegisterAction(new JSONStorableAction("GenerateHair", delegate { Run(Generate(GenerationMode.Hair)); }));
                RegisterAction(new JSONStorableAction("Cancel", Cancel));
                RegisterAction(new JSONStorableAction("Apply", delegate { Run(Apply()); }));
                RegisterAction(new JSONStorableAction("Undo", delegate { Run(Undo()); }));
                RegisterAction(new JSONStorableAction("CaptureStages", delegate { Run(StagePreview()); }));
                StartCoroutine(BackgroundConnect());
            }
            catch (Exception exception) { Fail(exception.Message); }
        }

        private UIDynamicButton Button(string text, UnityEngine.Events.UnityAction action, bool right)
        {
            UIDynamicButton button = CreateButton(text, right); button.button.onClick.AddListener(action);
            foreach (Text label in button.GetComponentsInChildren<Text>(true)) Style(label);
            return button;
        }
        private void Style(Text text) { if (text != null && font != null) text.font = font; }

        private InputField Input(string label, bool password, bool right, float height)
        {
            JSONStorableString value = new JSONStorableString("input_" + label, ""); value.isStorable = false; value.isRestorable = false;
            UIDynamicTextField holder = CreateTextField(value, right); holder.height = height;
            holder.UItext.text = ""; holder.UItext.enabled = false;
            holder.backgroundColor = new Color(.90f, .90f, .90f, 1);
            // VaM's display-text prefab auto-sizes empty text to zero height. Use
            // explicit stretch children so placeholders and editable text stay visible.
            Text editable = InputText(holder.transform, "EditableText", 26, new Color(.1f, .1f, .1f, 1));
            InputField input = holder.gameObject.AddComponent<InputField>(); input.textComponent = editable;
            input.targetGraphic = holder.backgroundImage;
            input.contentType = password ? InputField.ContentType.Password : InputField.ContentType.Standard;
            input.characterLimit = password ? 4096 : 16000;
            input.lineType = height > 80 ? InputField.LineType.MultiLineNewline : InputField.LineType.SingleLine;
            Text text = InputText(holder.transform, "Placeholder", 25, new Color(.3f, .3f, .3f, 1));
            text.text = label;
            input.placeholder = text;
            input.ForceLabelUpdate();
            return input;
        }

        private Text InputText(Transform parent, string name, int size, Color color)
        {
            GameObject child = new GameObject(name, typeof(RectTransform), typeof(Text));
            child.transform.SetParent(parent, false);
            Text text = child.GetComponent<Text>(); Style(text); text.fontSize = size;
            text.color = color; text.alignment = TextAnchor.MiddleLeft; text.raycastTarget = false;
            RectTransform rect = text.rectTransform; rect.anchorMin = Vector2.zero; rect.anchorMax = Vector2.one;
            rect.offsetMin = new Vector2(12, 6); rect.offsetMax = new Vector2(-12, -6);
            return text;
        }

        private void SelectPhoto(string view, string title)
        {
            if (busy) return;
            SuperController.singleton.GetMediaPathDialog(delegate(string path)
            {
                if (String.IsNullOrEmpty(path)) return;
                photos[view] = path;
                photoButtons[view].label = title + " · " + Wire.FileName(path);
            }, "jpg|jpeg|jfif|png|webp|bmp|tif|tiff|gif|heic|heif|avif", null, true);
        }
        private void ClearPhotos()
        {
            if (busy) return;
            photos.Clear(); for (int i = 0; i < Views.Length; i++) photoButtons[Views[i]].label = ViewLabels[i];
        }

        private IEnumerator BackgroundConnect()
        {
            yield return new WaitForSeconds(1);
            if (!busy) Run(Connect(false));
        }
        private IEnumerator Connect(bool announce)
        {
            string descriptor = SceneAdapter.Work + "/bridge.json";
            if (!FileManagerSecure.FileExists(descriptor)) throw new Exception("辅助程序尚未启动。请使用「启动照片捏脸」启动器");
            JSONClass bridge = JSON.Parse(FileManagerSecure.ReadAllText(descriptor)).AsObject;
            string endpoint = bridge["url"], bearer = bridge["token"];
            if (bridge["version"].AsInt != 1 || String.IsNullOrEmpty(endpoint) || !endpoint.StartsWith("http://127.0.0.1:") || String.IsNullOrEmpty(bearer))
                throw new Exception("辅助程序连接描述无效");
            url = endpoint; token = bearer;
            bool connected = false;
            try
            {
                JSONClass health = null;
                yield return Request("GET", "/v1/health", null, delegate(JSONClass json) { health = json; });
                if (health["version"].AsInt != 1 || (string)health["application_version"] != ApplicationVersion) throw new Exception("辅助程序版本不匹配，请重启 " + ApplicationVersion + " 辅助程序");
                yield return Request("GET", "/v1/config", null, delegate(JSONClass json) { config = json["config"].AsObject; });
                baseInput.text = config["base_url"]; modelInput.text = config["model"];
                reasoningInput.text = config["reasoning_effort"];
                headerInput.text = config["headers"].ToString();
                string api = config["protocol"];
                protocol.val = api == "claude" ? "Claude Messages" : api == "openai_responses" ? "OpenAI Responses" : "OpenAI Chat";
                JSONClass diagnostics = new JSONClass(); diagnostics["version"].AsInt = 1;
                diagnostics["bridge_connected"].AsBool = true; diagnostics["codecs"] = health["codecs"];
                diagnostics["application_version"] = health["application_version"];
                diagnostics["connected_at"] = DateTime.UtcNow.ToString("o");
                Wire.Save(SceneAdapter.Work + "/connection_report.json", diagnostics);
                message = "辅助程序已连接";
                connected = true;
                if (announce) ShowStatus();
            }
            finally { if (!connected) { url = null; token = null; } }
        }
        private IEnumerator SaveProvider()
        {
            if (String.IsNullOrEmpty(url)) yield return Connect(false);
            JSONClass headers;
            try { headers = JSON.Parse(String.IsNullOrEmpty(headerInput.text) ? "{}" : headerInput.text).AsObject; }
            catch { throw new Exception("自定义请求头必须是 JSON 对象"); }
            if (headers == null) throw new Exception("自定义请求头必须是 JSON 对象");
            JSONClass settings = new JSONClass();
            settings["protocol"] = protocol.val == "Claude Messages" ? "claude" : protocol.val == "OpenAI Responses" ? "openai_responses" : "openai_chat";
            settings["base_url"] = baseInput.text.Trim(); settings["model"] = modelInput.text.Trim(); settings["headers"] = headers;
            settings["reasoning_effort"] = reasoningInput.text.Trim();
            settings["timeout"].AsFloat = config == null ? 120 : config["timeout"].AsFloat;
            settings["max_output_tokens"].AsInt = config == null ? 12000 : config["max_output_tokens"].AsInt;
            JSONClass body = new JSONClass(); body["config"] = settings;
            if (!String.IsNullOrEmpty(keyInput.text)) body["key"] = keyInput.text;
            yield return Request("PUT", "/v1/config", body, null);
            keyInput.text = ""; config = settings; message = "供应商已加密保存";
        }
        private IEnumerator TestProvider()
        {
            yield return SaveProvider();
            yield return Request("POST", "/v1/test", new JSONClass(), delegate(JSONClass result) { message = result["message"]; });
            ShowStatus();
        }

        private sealed class BridgeClient : WebClient
        {
            protected override WebResponse GetWebResponse(WebRequest request)
            {
                try { return base.GetWebResponse(request); }
                catch (WebException error) { if (error.Response != null) return error.Response; throw; }
            }
            protected override WebResponse GetWebResponse(WebRequest request, IAsyncResult result)
            {
                try { return base.GetWebResponse(request, result); }
                catch (WebException error) { if (error.Response != null) return error.Response; throw; }
            }
        }
        private sealed class BridgeResult
        {
            public volatile bool Done;
            public byte[] Bytes;
            public Exception Error;
        }
        private IEnumerator Request(string method, string route, JSONClass body, Action<JSONClass> completed)
        {
            // WebClient async APIs avoid Unity's unreferenced UnityWebRequest module and
            // do not reference System.IO, which VaM prohibits even for in-memory streams.
            using (BridgeClient client = new BridgeClient())
            {
                client.Proxy = null;
                client.Headers["Authorization"] = "Bearer " + token;
                BridgeResult result = new BridgeResult();
                client.DownloadDataCompleted += delegate(object sender, DownloadDataCompletedEventArgs args)
                {
                    result.Error = args.Error;
                    if (!args.Cancelled && args.Error == null) result.Bytes = args.Result;
                    result.Done = true;
                };
                client.UploadDataCompleted += delegate(object sender, UploadDataCompletedEventArgs args)
                {
                    result.Error = args.Error;
                    if (!args.Cancelled && args.Error == null) result.Bytes = args.Result;
                    result.Done = true;
                };
                try
                {
                    Uri address = new Uri(url + route);
                    if (method == "GET") client.DownloadDataAsync(address);
                    else
                    {
                        client.Headers["Content-Type"] = "application/json";
                        byte[] payload = Encoding.UTF8.GetBytes(body == null ? "{}" : body.ToString());
                        client.UploadDataAsync(address, method, payload);
                    }
                    float testTimeout = config == null ? 140 : Mathf.Clamp(config["timeout"].AsFloat, 5, 600) + 20;
                    float deadline = Time.realtimeSinceStartup + (route == "/v1/test" ? testTimeout : method == "DELETE" ? 5 : 20);
                    while (!result.Done)
                    {
                        if (Time.realtimeSinceStartup > deadline || (cancelRequested && method != "DELETE"))
                            throw new Exception("辅助程序请求超时或已取消");
                        yield return null;
                    }
                    if (result.Error != null || result.Bytes == null)
                    {
                        // GetType().Name would introduce System.Reflection metadata,
                        // which VaM's plugin compiler explicitly disallows.
                        string kind = result.Error == null ? "EmptyResponse" : "TransportError";
                        WebException network = result.Error as WebException;
                        if (network != null)
                        {
                            kind += "/" + network.Status;
                            HttpWebResponse response = network.Response as HttpWebResponse;
                            if (response != null) kind += "/HTTP" + (int)response.StatusCode;
                        }
                        throw new Exception("无法连接辅助程序，请重新启动并连接（" + kind + "）");
                    }
                    if (result.Bytes.Length > 1000000) throw new Exception("辅助程序响应过大");
                    JSONClass data = null;
                    try { data = JSON.Parse(Encoding.UTF8.GetString(result.Bytes)).AsObject; } catch { }
                    if (data == null) throw new Exception("辅助程序返回无效数据");
                    if (data["error"] != null && !String.IsNullOrEmpty(data["error"])) throw new Exception(data["error"]);
                    if (completed != null) completed(data);
                }
                finally { client.CancelAsync(); }
            }
        }

        private IEnumerator Generate(string mode)
        {
            if (!photos.ContainsKey("front")) throw new Exception("请先选择正面头部照片");
            if (String.IsNullOrEmpty(url)) yield return Connect(false);
            if (session != null) { session.Dispose(); session = null; }
            ready = false; candidate = null; jobId = null; calls = 0; ClearPreview();
            session = new SceneAdapter(mode); message = "准备独立头部预览";
            yield return session.Create(containingAtom);
            foreach (string view in new string[] { "left", "right" })
                if (photos.ContainsKey(view)) session.Scene["cameras"][view] = session.CameraData(view, sideAngle.val);
            Wire.Save(session.Folder + "/scene.json", session.Scene);
            JSONClass frames = null;
            yield return session.Capture(photos.Keys, 0, delegate(JSONClass result) { frames = result; });
            JSONClass input = new JSONClass(); JSONClass paths = new JSONClass();
            foreach (KeyValuePair<string, string> pair in photos) paths[pair.Key] = Wire.Absolute(pair.Value);
            input["mode"] = mode;
            input["photos"] = paths; input["scene_path"] = Wire.Absolute(session.Folder + "/scene.json");
            input["reference_frames"] = frames; input["max_calls"].AsInt = 6;
            input["geometry_feedback"].AsBool = true;
            if (mode == GenerationMode.Face) input["seam_feedback"].AsBool = true;
            yield return Request("POST", "/v1/jobs", input, delegate(JSONClass status) { jobId = status["id"]; });
            int rendered = 0, geometryRevision = 0, lastGeometryPass = -1, seamRevision = 0;
            string seamPhase = null;
            Dictionary<int, string> generatedPaths = new Dictionary<int, string>();
            while (!cancelRequested)
            {
                JSONClass status = null;
                yield return Request("GET", "/v1/jobs/" + jobId, null, delegate(JSONClass data) { status = data; });
                message = status["message"]; calls = status["calls"].AsInt;
                generateButtons[mode].label = "生成中 · " + calls + "/6";
                if ((string)status["mode"] != mode) throw new Exception("辅助程序任务模式不匹配");
                string state = status["state"];
                if (state == "failed") throw new Exception(status["error"]);
                if (state == "cancelled") throw new Exception("任务已取消");
                int geometryPass = status.HasKey("geometry_pass") ? status["geometry_pass"].AsInt : 0;
                if (state == "awaiting_head_geometry" && (status["revision"].AsInt != geometryRevision || geometryPass != lastGeometryPass))
                {
                    string path = Wire.Absolute(status["geometry_request_path"]);
                    if (!path.StartsWith(Wire.Absolute(SceneAdapter.Work + "/jobs/" + jobId) + "/", StringComparison.OrdinalIgnoreCase))
                        throw new Exception("头部几何请求路径无效");
                    JSONClass request = JSON.Parse(FileManagerSecure.ReadAllText(path)).AsObject;
                    if ((string)request["job_id"] != jobId || request["revision"].AsInt != status["revision"].AsInt
                        || (request.HasKey("geometry_pass") ? request["geometry_pass"].AsInt : 0) != geometryPass)
                        throw new Exception("头部几何请求版本不匹配");
                    string geometryPath = null;
                    IEnumerator readback = session.ApplyHeadGeometry(request, delegate(string value) { geometryPath = value; });
                    if (geometryPass > 0 && mode == GenerationMode.Face) yield return OptionalReadback(readback);
                    else yield return readback;
                    JSONClass post = new JSONClass(); post["revision"] = status["revision"];
                    if (!String.IsNullOrEmpty(geometryPath)) post["geometry_path"] = geometryPath;
                    post["geometry_pass"].AsInt = geometryPass;
                    yield return Request("POST", "/v1/jobs/" + jobId + "/head-geometry", post, null);
                    geometryRevision = status["revision"].AsInt; lastGeometryPass = geometryPass;
                }
                if (state == "awaiting_skin_seam" && (status["revision"].AsInt != seamRevision || (string)status["seam_phase"] != seamPhase))
                {
                    if (mode != GenerationMode.Face) throw new Exception("仅容貌模式可校验脸颈过渡");
                    int revision = status["revision"].AsInt;
                    string phase = status["seam_phase"], path = Wire.Absolute(status["seam_request_path"]);
                    if (!path.StartsWith(Wire.Absolute(SceneAdapter.Work + "/jobs/" + jobId) + "/", StringComparison.OrdinalIgnoreCase))
                        throw new Exception("脸颈校验请求路径无效");
                    JSONClass request = JSON.Parse(FileManagerSecure.ReadAllText(path)).AsObject;
                    if (request == null || (string)request["job_id"] != jobId || request["revision"].AsInt != revision
                        || (string)request["phase"] != phase) throw new Exception("脸颈校验请求版本不匹配");
                    string textureRoot = Wire.Absolute("Custom/Atom/Person/Textures/VaMAutoFace/" + jobId) + "/";
                    JSONClass layer = request["textures"].AsObject;
                    if (layer == null) throw new Exception("缺少脸颈校验贴图");
                    foreach (string slot in layer.Keys)
                        if ((slot != "face_diffuse" && slot != "face_decal" && slot != "face_specular")
                            || !Wire.Absolute(layer[slot]).StartsWith(textureRoot, StringComparison.OrdinalIgnoreCase))
                            throw new Exception("脸颈校验贴图路径无效");
                    JSONClass seamFrames = null;
                    yield return OptionalReadback(session.CaptureSkinSeam(request, delegate(JSONClass value) { seamFrames = value; }));
                    JSONClass report = new JSONClass(); report["revision"].AsInt = revision; report["phase"] = phase;
                    if (seamFrames != null) report["frames"] = seamFrames;
                    JSONClass current = null;
                    yield return Request("GET", "/v1/jobs/" + jobId, null, delegate(JSONClass data) { current = data; });
                    // A stalled client may return after the bounded optional
                    // capture timed out. Do not abort a valid fallback candidate.
                    if ((string)current["state"] == "awaiting_skin_seam" && current["revision"].AsInt == revision
                        && (string)current["seam_phase"] == phase)
                        yield return Request("POST", "/v1/jobs/" + jobId + "/skin-seam", report, null);
                    seamRevision = revision; seamPhase = phase;
                }
                if ((state == "awaiting_render" && status["revision"].AsInt != rendered) || state == "ready")
                {
                    candidate = ReadCandidate(status["candidate_path"]);
                    if ((string)candidate["job_id"] != jobId || candidate["revision"].AsInt != status["revision"].AsInt
                        || CandidateScope.Read(candidate) != mode) throw new Exception("候选任务或版本不匹配");
                    string priorPath;
                    if (mode == GenerationMode.Hair && generatedPaths.TryGetValue(candidate["revision"].AsInt, out priorPath))
                        candidate["hair"]["native_path"] = priorPath;
                    yield return session.ApplyPreview(candidate);
                    if (mode == GenerationMode.Hair)
                    {
                        generatedPaths[candidate["revision"].AsInt] = session.HairPath;
                    }
                    JSONClass fresh = null;
                    rendered = status["revision"].AsInt;
                    yield return session.Capture(photos.Keys, rendered, delegate(JSONClass result) { fresh = result; });
                    foreach (string view in fresh.Keys) previewFrames[view] = fresh[view];
                    ShowPreview();
                    if (state == "ready")
                    {
                        ready = true; message = status["message"]; yield break;
                    }
                    JSONClass post = new JSONClass(); post["revision"].AsInt = rendered; post["frames"] = fresh;
                    if (mode == GenerationMode.Face)
                    {
                        JSONClass stages = null;
                        List<string> measuredViews = new List<string>();
                        foreach (string view in new string[] { "front", "left", "right" })
                            if (photos.ContainsKey(view)) measuredViews.Add(view);
                        yield return session.CaptureStages(candidate, delegate(JSONClass result) { stages = result; }, null, measuredViews);
                        JSONClass measurements = new JSONClass();
                        measurements["skin"] = stages["fixed_views"]["skin"];
                        measurements["makeup"] = stages["fixed_views"]["makeup"];
                        post["stages"] = measurements;
                    }
                    yield return Request("POST", "/v1/jobs/" + jobId + "/frames", post, null);
                }
                yield return new WaitForSeconds(.8f);
            }
            throw new Exception("任务已取消");
        }

        private JSONClass ReadCandidate(string path)
        {
            string full = Wire.Absolute(path), allowed = Wire.Absolute(SceneAdapter.Work + "/jobs") + "/";
            if (!full.StartsWith(allowed, StringComparison.OrdinalIgnoreCase)) throw new Exception("候选结果不在插件工作目录");
            JSONClass result = JSON.Parse(FileManagerSecure.ReadAllText(full)).AsObject;
            ValidateCandidate(result); return result;
        }
        private void ValidateCandidate(JSONClass result)
        {
            string mode = CandidateScope.Read(result);
            // Migrate the known legacy head-only field before enforcing the root allowlist.
            if (result["version"].AsInt == 1 && result.HasKey("native_hair_path"))
            { result["hair"]["native_path"] = result["native_hair_path"]; result.Remove("native_hair_path"); }
            HashSet<string> allowed = new HashSet<string> { "version", "mode", "job_id", "revision", "morphs", "hair", "textures", "character", "uv_set", "topology", "metrics", "materials" };
            foreach (string section in result.Keys)
                if (!allowed.Contains(section)) throw new Exception("头部预设包含不支持的非头部字段: " + section);
            if (!System.Text.RegularExpressions.Regex.IsMatch(result["job_id"], "^[A-Za-z0-9_-]{1,80}$")
                || result["revision"].AsInt < 0 || result["revision"].AsInt > 1000000)
                throw new Exception("头部预设标识或版本无效");
            if (CandidateScope.HasFace(mode))
            {
                JSONClass textures = result["textures"].AsObject;
                foreach (string name in new string[] {"face_diffuse", "face_decal", "face_neutral", "face_clear", "face_specular"})
                {
                    if (name != "face_diffuse" && name != "face_decal" && !textures.HasKey(name)) continue;
                    string path = Wire.Absolute(textures[name]);
                    string textureRoot = Wire.Absolute("Custom/Atom/Person/Textures/VaMAutoFace") + "/";
                    if (!path.StartsWith(textureRoot, StringComparison.OrdinalIgnoreCase) || !FileManagerSecure.FileExists(path))
                        throw new Exception("预设贴图不存在或不属于 VaMAutoFace");
                }
            }
        }

        private IEnumerator Apply()
        {
            if (!ready || candidate == null || session == null) throw new Exception("请先完成生成并检查预览");
            string mode = CandidateScope.Read(candidate);
            yield return session.ApplyTo(containingAtom, candidate, delegate(HeadSnapshot before) { undo = before; }, delegate { return cancelRequested; });
            message = mode == GenerationMode.Face ? "容貌已应用，当前发型未改动" : mode == GenerationMode.Hair ? "发型已应用，当前容貌未改动" : "头部预设已应用，可撤销";
        }
        private IEnumerator StagePreview()
        {
            if (!ready || candidate == null || session == null) throw new Exception("请先完成生成并检查预览");
            JSONClass stages = null;
            yield return session.CaptureStages(candidate, delegate(JSONClass result) { stages = result; });
            ShowPreview(); message = "分项图已保存至当前预览会话";
            if (stages.HasKey("shape"))
            {
                SuperController.singleton.GetMediaPathDialog(delegate(string path)
                {
                    if (!String.IsNullOrEmpty(path)) ShowPreviewImage(path);
                }, "png", session.Folder, true);
            }
        }
        private IEnumerator Undo()
        {
            if (undo == null) throw new Exception("没有可撤销的应用");
            HeadSnapshot previous = undo; previous.Restore(); yield return previous.WaitRestored();
            undo = null; message = "已撤销本次应用涉及的项目";
        }

        private void SavePreset()
        {
            if (busy || !ready || candidate == null) { Fail("请先完成生成"); return; }
            try
            {
                string folder = "Custom/Atom/Person/Appearance/VaMAutoFace";
                FileManagerSecure.CreateDirectory(folder);
                string mode = CandidateScope.Read(candidate);
                string prefix = mode == GenerationMode.Face ? "Face_" : mode == GenerationMode.Hair ? "Hair_" : "Head_";
                string path = folder + "/" + prefix + DateTime.Now.ToString("yyyyMMdd_HHmmss") + "_" + Guid.NewGuid().ToString("N").Substring(0, 8) + ".autoface.json";
                Wire.Save(path, candidate); message = "头部预设已保存"; ShowStatus();
            }
            catch (Exception exception) { Fail(exception.Message); }
        }
        private void LoadPreset()
        {
            if (busy) return;
            SuperController.singleton.GetMediaPathDialog(delegate(string path)
            {
                if (!String.IsNullOrEmpty(path)) Run(LoadPresetRoutine(path));
            }, "json", "Custom/Atom/Person/Appearance/VaMAutoFace", true);
        }
        private IEnumerator LoadPresetRoutine(string path)
        {
            JSONClass loaded = JSON.Parse(FileManagerSecure.ReadAllText(path)).AsObject;
            ValidateCandidate(loaded);
            if (session != null) session.Dispose();
            ClearPreview(); session = new SceneAdapter(CandidateScope.Read(loaded));
            yield return session.Create(containingAtom);
            candidate = loaded; yield return session.ApplyPreview(candidate);
            yield return session.Capture(Views, candidate["revision"].AsInt, delegate(JSONClass result)
            { previewFrames.Clear(); foreach (string view in result.Keys) previewFrames[view] = result[view]; });
            ready = true; message = "预设已载入预览"; ShowPreview();
        }

        private void ClearPreview()
        {
            previewFrames.Clear();
            if (previewImage != null) { previewImage.texture = null; previewImage.color = Color.clear; }
            if (displayedPreview != null) { Destroy(displayedPreview); displayedPreview = null; }
        }

        private void ShowPreview()
        {
            if (previewImage == null || viewChooser == null) return;
            int index = viewChooser.choices.IndexOf(viewChooser.val); if (index < 0) return;
            string path;
            if (!previewFrames.TryGetValue(Views[index], out path)) return;
            ShowPreviewImage(path);
        }
        private void ShowPreviewImage(string path)
        {
            if (previewImage == null || !FileManagerSecure.FileExists(path)) return;
            Texture2D image = new Texture2D(2, 2, TextureFormat.RGB24, false);
            if (!image.LoadImage(FileManagerSecure.ReadAllBytes(path))) { Destroy(image); return; }
            if (displayedPreview != null) Destroy(displayedPreview);
            displayedPreview = image; previewImage.texture = image; previewImage.color = Color.white;
        }

        private IEnumerator OptionalReadback(IEnumerator routine)
        {
            // Flatten just the optional preview probe: a native readback failure
            // leaves geometry_path unset, so the helper retains the first surface.
            // Cancellation is still owned by Guard, which also disposes this stack.
            Stack<IEnumerator> stack = new Stack<IEnumerator>(); stack.Push(routine);
            try
            {
                while (stack.Count > 0)
                {
                    object value = null; bool more = false, failed = false;
                    try { more = stack.Peek().MoveNext(); if (more) value = stack.Peek().Current; }
                    catch (Exception) { failed = true; }
                    if (failed) yield break;
                    if (!more)
                    {
                        IDisposable finished = stack.Pop() as IDisposable; if (finished != null) finished.Dispose();
                        continue;
                    }
                    IEnumerator nested = value as IEnumerator;
                    if (nested != null) stack.Push(nested); else yield return value;
                }
            }
            finally
            {
                while (stack.Count > 0)
                { IDisposable unfinished = stack.Pop() as IDisposable; if (unfinished != null) unfinished.Dispose(); }
            }
        }

        private void Run(IEnumerator routine, bool resourceOnly = false)
        {
            if (busy) return;
            busy = true; cancelRequested = false; error = ""; hairOperation = resourceOnly;
            StartCoroutine(Guard(routine, resourceOnly));
        }
        private IEnumerator Guard(IEnumerator routine, bool resourceOnly)
        {
            Stack<IEnumerator> stack = new Stack<IEnumerator>(); stack.Push(routine);
            activeStack = stack;
            Exception failure = null;
            while (stack.Count > 0)
            {
                object value = null; bool more = false;
                try
                {
                    if (cancelRequested) throw new Exception("任务已取消");
                    more = stack.Peek().MoveNext(); if (more) value = stack.Peek().Current;
                }
                catch (Exception exception) { failure = exception; }
                if (failure != null) break;
                if (!more) { IDisposable disposable = stack.Pop() as IDisposable; if (disposable != null) disposable.Dispose(); continue; }
                IEnumerator nested = value as IEnumerator;
                if (nested != null) stack.Push(nested); else yield return value;
            }
            while (stack.Count > 0)
            { IDisposable disposable = stack.Pop() as IDisposable; if (disposable != null) disposable.Dispose(); }
            activeStack = null;
            busy = false; hairOperation = false;
            if (generateButtons.ContainsKey(GenerationMode.Face)) generateButtons[GenerationMode.Face].label = "生成容貌";
            if (generateButtons.ContainsKey(GenerationMode.Hair)) generateButtons[GenerationMode.Hair].label = "生成发型";
            if (failure != null)
            {
                if (!resourceOnly)
                {
                    ready = false; ClearPreview();
                    if (!String.IsNullOrEmpty(jobId)) StartCoroutine(CancelRemote());
                    if (session != null) { session.Dispose(); session = null; }
                }
                Fail(failure.Message);
            }
        }
        private void Cancel()
        {
            if (hairOperation) { message = "正在完成发型资源操作"; ShowStatus(); return; }
            cancelRequested = true; ready = false; message = "正在取消";
            if (!String.IsNullOrEmpty(jobId)) StartCoroutine(CancelRemote());
            if (!busy && session != null) { session.Dispose(); session = null; message = "任务已取消"; }
        }
        private IEnumerator CancelRemote()
        {
            if (String.IsNullOrEmpty(url) || String.IsNullOrEmpty(jobId)) yield break;
            IEnumerator routine = Request("DELETE", "/v1/jobs/" + jobId, null, null);
            while (true)
            {
                bool more = false; object value = null;
                try { more = routine.MoveNext(); if (more) value = routine.Current; } catch { break; }
                if (!more) break; yield return value;
            }
            IDisposable disposable = routine as IDisposable; if (disposable != null) disposable.Dispose();
        }
        private void Fail(string text)
        {
            error = text; message = "操作未完成";
            SuperController.LogError("VaMAutoFace: " + text); ShowStatus();
        }
        private void ShowStatus()
        {
            string text = "VaMAutoFace\n\n" + message + "\n模型请求 " + calls + "/6";
            if (!String.IsNullOrEmpty(error)) text += "\n\n" + error;
            if (candidate != null && candidate.HasKey("metrics"))
            {
                JSONClass metrics = candidate["metrics"].AsObject;
                if (metrics != null && metrics.HasKey("completion")) text += CompletionStatus(metrics["completion"].AsObject);
            }
            SuperController.AlertUser(text, null, null);
        }
        private static string CompletionStatus(JSONClass summary)
        {
            if (summary == null) return "";
            Dictionary<string, string> labels = new Dictionary<string, string> {
                { "left_eye", "左眼" }, { "right_eye", "右眼" }, { "left_brow", "左眉" }, { "right_brow", "右眉" },
                { "nose", "鼻" }, { "mouth", "唇口" }, { "left_jaw", "左颌" }, { "right_jaw", "右颌" },
                { "chin", "下巴" }, { "left_cheek", "左脸颊" }, { "right_cheek", "右脸颊" }, { "forehead", "额头" },
                { "brow_left", "左眉妆" }, { "brow_right", "右眉妆" }, { "lip", "唇妆" },
                { "eyeliner_left", "左眼线" }, { "eyeliner_right", "右眼线" }, { "eyeshadow_left", "左眼影" },
                { "eyeshadow_right", "右眼影" }, { "blush_left", "左腮红" }, { "blush_right", "右腮红" },
                { "brow", "未分侧眉妆" }, { "blush", "未分侧腮红" }, { "eyeliner", "未分侧眼线" }, { "eyeshadow", "未分侧眼影" },
                { "skin", "肤色" }, { "iris", "虹膜" }
            };
            StringBuilder result = new StringBuilder();
            foreach (string group in new string[] { "geometry", "makeup", "skin", "iris" })
            {
                if (!summary.HasKey(group)) continue;
                JSONClass entries = summary[group].AsObject;
                if (entries == null) continue;
                if (group == "skin" || group == "iris")
                {
                    result.Append("\n").Append(labels[group]).Append("：").Append(CompletionLabel(entries));
                    if (group == "skin" && entries.HasKey("palette_mode") && (string)entries["palette_mode"] == "chroma_only")
                        result.Append("（仅采用照片色度，保留原亮度）");
                    continue;
                }
                result.Append(group == "geometry" ? "\n\n五官来源" : "\n\n妆容来源");
                foreach (string key in new string[] { "photo", "other_view", "mirror", "preserve" })
                {
                    List<string> regions = new List<string>();
                    foreach (string region in entries.Keys)
                    {
                        if (!labels.ContainsKey(region) || (string)entries[region]["source"] != key) continue;
                        JSONClass row = entries[region].AsObject;
                        List<string> evidence = new List<string>();
                        JSONClass measured = row.HasKey("measured_columns") ? row["measured_columns"].AsObject : null;
                        if (measured != null)
                            foreach (string view in new string[] { "front", "left", "right" })
                                if (measured.HasKey(view) && measured[view].AsInt > 0)
                                    evidence.Add((view == "front" ? "正面" : view == "left" ? "左侧照" : "右侧照") + measured[view].AsInt + "列");
                        if (row.HasKey("mirrored_columns") && row["mirrored_columns"].AsInt > 0)
                            evidence.Add("对称补全" + row["mirrored_columns"].AsInt + "列");
                        if (row.HasKey("preserved_columns") && row["preserved_columns"].AsInt > 0)
                            evidence.Add("保留原状" + row["preserved_columns"].AsInt + "列");
                        if (row.HasKey("native_tail_aligned") && row["native_tail_aligned"].AsBool)
                            evidence.Add("原眉尾衔接（非照片）");
                        regions.Add(labels[region] + (evidence.Count == 0 ? "" : "（" + String.Join("、", evidence.ToArray()) + "）"));
                    }
                    if (regions.Count > 0) result.Append("\n").Append(CompletionLabel(key)).Append("：").Append(String.Join("、", regions.ToArray()));
                }
            }
            return result.ToString();
        }

        private static string CompletionLabel(JSONClass row) { return CompletionLabel((string)row["source"]); }
        private static string CompletionLabel(string source)
        {
            return source == "photo" ? "照片可见" : source == "other_view" ? "其他视角提供"
                : source == "mirror" ? "对称补全" : "保留原状";
        }

        private void OnDestroy()
        {
            cancelRequested = true;
            if (activeStack != null)
                while (activeStack.Count > 0)
                {
                    IDisposable disposable = activeStack.Pop() as IDisposable;
                    try { if (disposable != null) disposable.Dispose(); } catch { }
                }
            if (!String.IsNullOrEmpty(jobId) && SuperController.singleton != null)
                SuperController.singleton.StartCoroutine(CancelRemote());
            if (session != null) { session.Dispose(); session = null; }
            if (displayedPreview != null) Destroy(displayedPreview);
        }
    }
}
