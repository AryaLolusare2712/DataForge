require_relative "../release_artifacts"

def archive(entries)
  script = <<~'PY'
    import io, json, stat, sys, zipfile
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as z:
        for entry in json.loads(sys.argv[1]):
            info = zipfile.ZipInfo(entry['name'])
            info.external_attr = entry.get('mode', stat.S_IFREG | 0o600) << 16
            z.writestr(info, entry['data'])
    sys.stdout.buffer.write(output.getvalue())
  PY
  output, error, status = Open3.capture3("python3", "-c", script, JSON.generate(entries))
  raise error unless status.success?
  output
end

def rejected(label)
  begin
    yield
  rescue StandardError
    return
  end
  raise "accepted unsafe release case: #{label}"
end

ReleaseArtifacts.define_singleton_method(:gh) do |endpoint, destination: nil|
  bytes = @responses.fetch(endpoint)
  destination ? File.binwrite(destination, bytes) : bytes
end
checks = 0
output = StringIO.new("".b)
ReleaseArtifacts.copy_bounded(StringIO.new("1234"), output, 4)
raise "bounded transport changed the body" unless output.string == "1234"
rejected("artifact transport byte limit") { ReleaseArtifacts.copy_bounded(StringIO.new("12345"), StringIO.new("".b), 4) }
checks += 2
Dir.mktmpdir("df-artifact-policy-") do |tmp|
  # Small ordinary files exercise boundary checks without allocating large archives.
  [
    [[{"name" => "a", "data" => "1234"}], 4, 4, true],
    [[{"name" => "a", "data" => "12345"}], 4, 8, false],
    [[{"name" => "a", "data" => "1234"}, {"name" => "b", "data" => "1234"}], 4, 7, false],
    [(1..4).map { |i| {"name" => i.to_s, "data" => ""} }, 4, 8, false],
    [[{"name" => "INSTALLERS.json", "data" => " " * (ReleaseArtifacts::MAX_MANIFEST_BYTES + 1)}], ReleaseArtifacts::MAX_INSTALLER_BYTES, ReleaseArtifacts::MAX_ARTIFACT_BYTES, false]
  ].each_with_index do |(files, file_limit, total_limit, accepted), i|
    zip = File.join(tmp, "bounded-#{i}.zip")
    destination = File.join(tmp, "bounded-#{i}")
    File.binwrite(zip, archive(files))
    Dir.mkdir(destination)
    extract = -> { ReleaseArtifacts.extract(zip, destination, max_file_bytes: file_limit, max_total_bytes: total_limit) }
    accepted ? extract.call : rejected("archive byte/count limits", &extract)
    raise "bounds must be checked before extraction" if !accepted && !Dir.empty?(destination)
    checks += 1
  end
  previous_optimize = ENV["PYTHONOPTIMIZE"]
  begin
    ENV["PYTHONOPTIMIZE"] = "1"
    zip = File.join(tmp, "optimized.zip")
    destination = File.join(tmp, "optimized")
    File.binwrite(zip, archive([{"name" => "ordinary.txt", "data" => "12345"}]))
    Dir.mkdir(destination)
    rejected("bounds remain enforced under optimized Python") do
      ReleaseArtifacts.extract(zip, destination, max_file_bytes: 4, max_total_bytes: 8)
    end
    raise "optimized Python bypassed pre-extraction validation" unless Dir.empty?(destination)
    checks += 1
  ensure
    previous_optimize.nil? ? ENV.delete("PYTHONOPTIMIZE") : ENV["PYTHONOPTIMIZE"] = previous_optimize
  end
  Dir.chdir(tmp) do
    FileUtils.mkdir_p("apps/desktop/src-tauri")
    File.write("apps/desktop/src-tauri/Cargo.toml", "version = \"0.3.0\"\n")
    ENV.update("TAG" => "v0.3.0", "GH_REPO" => "test/repo", "RUN_ID" => "123", "TARGET_SHA" => "tested-commit")
    artifacts = {}
    ReleaseArtifacts::INVENTORY.each_with_index do |(platform, (arch, extensions, aliases)), i|
      entries = extensions.map do |extension|
        {"platform" => platform, "arch" => arch, "filename" => "DataForge_0.3.0_#{extension == '.AppImage' ? 'x86_64' : aliases.first}#{extension == '.msi' ? '_en-US' : extension == '.exe' ? '-setup' : ''}#{extension}", "sha256" => Digest::SHA256.hexdigest("installer")}
      end
      files = entries.map { |entry| {"name" => entry.fetch("filename"), "data" => "installer"} }
      files << {"name" => "INSTALLERS.json", "data" => JSON.generate({"version" => "0.3.0", "assets" => entries})}
      artifacts[platform] = {"id" => (i + 1).to_s, "entries" => entries, "files" => files}
    end
    run_collect = lambda do |mutation = nil|
      FileUtils.rm_rf("release-assets")
      responses = {}
      artifacts.each do |platform, data|
        files = Marshal.load(Marshal.dump(data.fetch("files")))
        mutation.call(platform, files) if mutation
        zip = archive(files)
        id = data.fetch("id")
        digest = Digest::SHA256.hexdigest(zip)
        ENV["#{platform.upcase}_ID"] = id
        ENV["#{platform.upcase}_DIGEST"] = digest
        label = platform == "macos" ? "arm64" : "x64"
        endpoint = "repos/test/repo/actions/artifacts/#{id}"
        responses[endpoint] = JSON.generate({"id" => id.to_i, "name" => "dataforge-#{platform}-#{label}", "expired" => false,
          "digest" => "sha256:#{digest}", "workflow_run" => {"id" => 123, "head_sha" => "tested-commit"}})
        responses["#{endpoint}/zip"] = zip
      end
      ReleaseArtifacts.instance_variable_set(:@responses, responses)
      ReleaseArtifacts.collect
    end
    run_collect.call
    release = JSON.parse(File.read("release-assets/RELEASE.json"))
    raise "wrong published inventory" unless release.fetch("version") == "0.3.0" && release.fetch("assets").size == 5 && Dir.children("release-assets").size == 7
    checks += 1
    {
      "extra file" => ->(files) { files << {"name" => "evil.exe", "data" => "payload"} },
      "duplicate path" => ->(files) { files << files.first.dup },
      "duplicate basename case" => ->(files) { files << files.first.merge("name" => files.first.fetch("name").upcase) },
      "nested basename" => ->(files) { files << files.first.merge("name" => "nested/" + files.first.fetch("name")) },
      "traversal" => ->(files) { files.first["name"] = "../outside" },
      "symlink" => ->(files) { files.first["mode"] = 0o120777 },
      "directory" => ->(files) { files.first["mode"] = 0o040700 },
      "wrong file digest" => ->(files) { files.first["data"] = "tampered" },
      "missing installer" => ->(files) { files.shift },
      "older manifest version" => ->(files) { files.last["data"] = files.last.fetch("data").sub("0.3.0", "0.2.0") },
      "wrong arch" => ->(files) { files.last["data"] = files.last.fetch("data").gsub("aarch64", "x86_64") }
    }.each do |label, mutate|
      rejected(label) { run_collect.call(->(platform, files) { mutate.call(files) if platform == "macos" }) }
      checks += 1
    end
    # Use the real collector with malicious API identity and immutable-archive digest responses.
    run_collect.call
    base = Marshal.load(Marshal.dump(ReleaseArtifacts.instance_variable_get(:@responses)))
    endpoint = "repos/test/repo/actions/artifacts/1"
    [ ["id", 999], ["name", "dataforge-audit"], ["expired", true], ["digest", "sha256:" + "0" * 64],
      ["workflow_run", {"id" => 999, "head_sha" => "tested-commit"}],
      ["workflow_run", {"id" => 123, "head_sha" => "other-commit"}] ].each do |key, value|
      responses = base.dup
      meta = JSON.parse(responses.fetch(endpoint))
      meta[key] = value
      responses[endpoint] = JSON.generate(meta)
      ReleaseArtifacts.instance_variable_set(:@responses, responses)
      FileUtils.rm_rf("release-assets")
      rejected("API #{key}") { ReleaseArtifacts.collect }
      checks += 1
    end
    responses = base.dup
    responses["#{endpoint}/zip"] += "tampered archive"
    ReleaseArtifacts.instance_variable_set(:@responses, responses)
    FileUtils.rm_rf("release-assets")
    rejected("archive digest") { ReleaseArtifacts.collect }
    checks += 1
    ENV["MACOS_ID"] = ENV.fetch("WINDOWS_ID")
    rejected("duplicate ID") { ReleaseArtifacts.collect }
    checks += 1
    ENV["TAG"] = "v0.4.0"
    rejected("new tag on old build") { ReleaseArtifacts.collect }
    checks += 1
  end
end
puts "Release artifacts passed: #{checks} inventory, ZIP, identity, digest, and replay cases"
