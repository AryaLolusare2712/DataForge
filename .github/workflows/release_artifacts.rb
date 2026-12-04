require "json"
require "digest"
require "fileutils"
require "open3"
require "tmpdir"

module ReleaseArtifacts
  INVENTORY = {
    "macos" => ["aarch64", %w[.dmg], %w[aarch64 arm64]],
    "windows" => ["x86_64", %w[.exe .msi], %w[x64 x86_64]],
    "linux" => ["x86_64", %w[.deb .AppImage], %w[amd64 x86_64]]
  }.freeze

  def self.version
    File.read("apps/desktop/src-tauri/Cargo.toml").match(/^version = "([0-9]+\.[0-9]+\.[0-9]+)"$/)[1]
  end

  def self.validate(entries, platform, arch, version)
    expected_arch, extensions, aliases = INVENTORY.fetch(platform)
    raise "wrong architecture" unless arch == expected_arch
    names = entries.map { |e| e.fetch("filename") }
    raise "duplicate basenames" unless names.map(&:downcase).uniq.size == names.size
    raise "wrong installer inventory" unless names.map { |n| File.extname(n) }.sort == extensions.sort
    entries.each do |e|
      name = e.fetch("filename")
      stem = name.delete_suffix(File.extname(name)).delete_suffix("-setup")
      stem = stem.delete_suffix("_en-US") if File.extname(name) == ".msi"
      raise "unsafe or unexpected installer" unless name.match?(/\A[A-Za-z0-9_.-]+\z/) &&
        !name.include?("..") && aliases.any? { |a| stem == "DataForge_#{version}_#{a}" }
      raise "wrong platform metadata" unless e.fetch("platform") == platform && e.fetch("arch") == arch
      raise "invalid digest" unless e.fetch("sha256").match?(/\A[0-9a-f]{64}\z/)
    end
  end

  def self.prepare
    platform, arch = ENV.fetch("PLATFORM"), ENV.fetch("ARCH")
    files = ENV.fetch("BUNDLE_GLOBS").lines.flat_map { |glob| Dir.glob(glob.strip) }
    entries = files.map do |file|
      raise "installer must be a regular file" unless File.file?(file) && !File.symlink?(file)
      {"platform" => platform, "arch" => arch, "filename" => File.basename(file), "sha256" => Digest::SHA256.file(file).hexdigest}
    end
    validate(entries, platform, arch, version)
    Dir.mkdir("installer-assets")
    files.each { |file| FileUtils.cp(file, "installer-assets") }
    File.write("installer-assets/INSTALLERS.json", JSON.generate({"version" => version, "assets" => entries}))
  end

  # Inspect the complete ZIP directory before extracting anything; do not merge artifacts.
  def self.extract(archive, destination)
    script = <<~'PY'
      import pathlib, stat, sys, zipfile
      with zipfile.ZipFile(sys.argv[1]) as z:
          entries = z.infolist()
          names = [e.filename for e in entries]
          assert len(names) == len(set(n.casefold() for n in names)), 'duplicate ZIP paths/basenames'
          for e in entries:
              assert e.filename and '/' not in e.filename and '\\' not in e.filename and '..' not in e.filename, 'unsafe ZIP path'
              assert not e.is_dir() and stat.S_IFMT(e.external_attr >> 16) in (0, stat.S_IFREG), 'non-file ZIP entry'
          for e in entries:
              with open(pathlib.Path(sys.argv[2]) / e.filename, 'xb') as f:
                  with z.open(e) as source:
                      import shutil
                      shutil.copyfileobj(source, f)
    PY
    _, err, status = Open3.capture3("python3", "-c", script, archive, destination)
    raise "invalid artifact ZIP: #{err}" unless status.success?
  end

  def self.gh(*args)
    output, error, status = Open3.capture3("gh", "api", *args)
    raise "artifact API request failed: #{error}" unless status.success?
    output
  end

  def self.collect
    expected_version = version
    raise "tag must match the built version" unless ENV.fetch("TAG") == "v#{expected_version}"
    ids = INVENTORY.keys.map { |p| ENV.fetch("#{p.upcase}_ID") }
    raise "missing or duplicate artifact IDs" unless ids.all? { |id| id.match?(/\A[1-9][0-9]*\z/) } && ids.uniq.size == 3
    Dir.mkdir("release-assets")
    entries = []
    INVENTORY.each do |platform, (arch, _, _)|
      id = ENV.fetch("#{platform.upcase}_ID")
      digest = ENV.fetch("#{platform.upcase}_DIGEST")
      raise "invalid artifact digest" unless digest.match?(/\A[0-9a-f]{64}\z/)
      endpoint = "repos/#{ENV.fetch('GH_REPO')}/actions/artifacts/#{id}"
      artifact = JSON.parse(gh(endpoint))
      label = platform == "macos" ? "arm64" : "x64"
      raise "artifact identity mismatch" unless artifact.fetch("id").to_s == id &&
        artifact.fetch("name") == "dataforge-#{platform}-#{label}" && !artifact.fetch("expired") &&
        artifact.fetch("workflow_run").fetch("id").to_s == ENV.fetch("RUN_ID") &&
        artifact.fetch("workflow_run").fetch("head_sha") == ENV.fetch("TARGET_SHA") &&
        artifact.fetch("digest") == "sha256:#{digest}"
      Dir.mktmpdir("df-release-") do |tmp|
        zip = File.join(tmp, "artifact.zip")
        File.binwrite(zip, gh("#{endpoint}/zip"))
        raise "artifact archive digest mismatch" unless Digest::SHA256.file(zip).hexdigest == digest
        contents = File.join(tmp, "contents")
        Dir.mkdir(contents)
        extract(zip, contents)
        manifest = JSON.parse(File.read(File.join(contents, "INSTALLERS.json")))
        raise "build version mismatch" unless manifest.fetch("version") == expected_version
        built = manifest.fetch("assets")
        validate(built, platform, arch, expected_version)
        raise "unexpected artifact files" unless Dir.children(contents).sort == (built.map { |e| e.fetch("filename") } + ["INSTALLERS.json"]).sort
        built.each do |e|
          file = File.join(contents, e.fetch("filename"))
          raise "installer digest mismatch" unless Digest::SHA256.file(file).hexdigest == e.fetch("sha256")
          raise "duplicate release basename" if entries.any? { |old| old.fetch("filename").casecmp?(e.fetch("filename")) }
          FileUtils.cp(file, "release-assets")
          entries << e
        end
      end
    end
    entries.sort_by! { |e| e.fetch("filename") }
    File.write("release-assets/RELEASE.json", JSON.generate({"version" => expected_version, "assets" => entries}))
    File.write("release-assets/SHA256SUMS.txt", entries.map { |e| "#{e.fetch('sha256')}  #{e.fetch('filename')}\n" }.join)
  end
end

if $PROGRAM_NAME == __FILE__
  case ARGV.fetch(0)
  when "prepare" then ReleaseArtifacts.prepare
  when "collect" then ReleaseArtifacts.collect
  else raise "unknown release artifact command"
  end
end
