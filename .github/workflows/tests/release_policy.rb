# Run with: ruby .github/workflows/tests/release_policy.rb
require "yaml"
require "open3"
require "tmpdir"
require "fileutils"

workflows = File.expand_path("..", __dir__)
release = YAML.load_file(File.join(workflows, "desktop-release.yml"))
publish = release.fetch("jobs").fetch("publish-release")
raise "publication must require builds, tests and security" unless
  %w[build-macos build-windows build-linux test-gate security-gate].all? { |job| publish.fetch("needs").include?(job) }
raise "publication must retain the success gate" unless publish.fetch("if").include?("success()")

{ "test-gate" => "ci-3os.yml", "security-gate" => "security-audit.yml" }.each do |job, file|
  raise "release must reuse the checked commit's gates" unless
    release.fetch("jobs").fetch(job).fetch("uses") == "$/.github/workflows/#{file}"
  workflow = YAML.load_file(File.join(workflows, file))
  events = workflow["on"] || workflow[true] # Psych uses YAML 1.1 booleans.
  raise "gate must be callable by the release workflow" unless events.key?("workflow_call")
  workflow.fetch("jobs").each_value do |gate|
    gate.fetch("steps").each do |step|
      next unless step.fetch("uses", "").start_with?("actions/checkout@")
      raise "checkout must test the released SHA" unless step.fetch("with").fetch("ref") == '${{ github.sha }}'
    end
  end
end

steps = publish.fetch("steps")
download = steps.find { |step| step["name"] == "Download and verify exact installer artifact IDs" }
raise "publication must verify exact build outputs" unless download.fetch("run") == "ruby .github/workflows/release_artifacts.rb collect"
%w[macos windows linux].each do |platform|
  build = release.fetch("jobs").fetch("build-#{platform}")
  raise "must build via the local reusable workflow" unless build.fetch("uses") == "$/.github/workflows/desktop-build.yml"
  raise "builds must not receive the release signing secret" if build.key?("secrets")
  %w[id digest].each do |field|
    raise "must bind each artifact to its build job output" unless
      download.fetch("env").fetch("#{platform.upcase}_#{field.upcase}") == "${{ needs.build-#{platform}.outputs.artifact_#{field} }}"
  end
end
build = YAML.load_file(File.join(workflows, "desktop-build.yml")).fetch("jobs").fetch("build")
raise "must export immutable artifact identity and digest" unless build.fetch("outputs") == {
  "artifact_id" => '${{ steps.installers.outputs.artifact-id }}', "artifact_digest" => '${{ steps.installers.outputs.artifact-digest }}'
}
raise "must sign structured metadata" unless steps.find { |step| step["name"] == "Compute & sign SHA256SUMS.txt" }.fetch("run").include?("for manifest in SHA256SUMS.txt RELEASE.json")
ci = YAML.load_file(File.join(workflows, "ci-3os.yml"))
cache = ci.fetch("jobs").fetch("test-suite").fetch("steps").find { |step| step["name"] == "Cache Cargo registry, git, and test build" }.fetch("with")
%w[runner.os runner.arch rustc Cargo.lock flags].each { |key| raise "cache missing #{key}" unless cache.fetch("key").include?(key) }
%w[registry git/db src-tauri/target].each { |path| raise "cache missing #{path}" unless cache.fetch("path").include?(path) }
check_tag = steps.find { |step| step["name"] == "Reject a release tag targeting a different commit" }.fetch("run")
upload = steps.find { |step| step["name"] == "Upload assets to GitHub Release" }.fetch("run")

def run!(directory, *command)
  output, error, status = Open3.capture3(*command, chdir: directory)
  raise "#{command.first} failed: #{error}" unless status.success?
  output.strip
end

Dir.mktmpdir("dataforge-release-policy-") do |directory|
  run!(directory, "git", "init", "--quiet")
  run!(directory, "git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--quiet", "--allow-empty", "-m", "tested")
  tested_sha = run!(directory, "git", "rev-parse", "HEAD")
  run!(directory, "git", "tag", "v-tested")
  run!(directory, "git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "tag", "-a", "v-annotated", "-m", "tested", tested_sha)
  run!(directory, "git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "--quiet", "--allow-empty", "-m", "untested")
  run!(directory, "git", "tag", "v-other")
  { "v-tested" => true, "v-annotated" => true, "v-new" => true, "v-other" => false, "invalid tag" => false }.each do |tag, expected|
    _, _, status = Open3.capture3({"TAG" => tag, "TARGET_SHA" => tested_sha}, "bash", "-e", "-c", check_tag, chdir: directory)
    raise "incorrect release policy for #{tag}" unless status.success? == expected
  end

  bin = File.join(directory, "bin")
  FileUtils.mkdir_p([bin, File.join(directory, "release-assets")])
  File.write(File.join(directory, "bin", "gh"), <<~'SH')
    #!/bin/sh
    if [ "$1" = api ]; then
      [ "${TEST_API_FAILURE:-0}" = 0 ] || exit 1
      printf '%s\n' "$TEST_TAG_SHA"
    elif [ "$1:$2" = release:upload ]; then
      printf 'uploaded\n' >> "$TEST_LOG"
    elif [ "$1:$2" = release:view ]; then
      exit 0
    else
      exit 1
    fi
  SH
  File.chmod(0o700, File.join(bin, "gh"))
  [ [tested_sha, "0", true], ["different-commit", "0", false], [tested_sha, "1", false] ].each do |tag_sha, api_failure, expected|
    log = File.join(directory, "upload.log")
    FileUtils.rm_f(log)
    env = {"PATH" => "#{bin}:#{ENV.fetch('PATH')}", "TAG" => "v-tested", "TARGET_SHA" => tested_sha,
           "GH_REPO" => "test/repo", "TEST_TAG_SHA" => tag_sha, "TEST_API_FAILURE" => api_failure, "TEST_LOG" => log}
    _, _, status = Open3.capture3(env, "bash", "-e", "-c", upload, chdir: directory)
    raise "incorrect publication SHA policy" unless status.success? == expected && File.exist?(log) == expected
  end
end
puts "Release policy passed: exact artifact IDs/digests, signed metadata, Cargo cache, required gates, exact-SHA checkouts, five tag cases, three upload cases"
