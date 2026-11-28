// CI của AI_Core: dựng môi trường Python từ đầu rồi chạy ba suite (ci/test.sh). KHÔNG deploy.
// Không cần .env, data/ hay mật khẩu. Chạy trên agent cô lập (nhãn ci-linux).
// Xanh nghĩa là code qua các kiểm tra bắt buộc, KHÔNG xác nhận chất lượng dự báo. Không chạy mmf holdout.
// Bản pilot: chưa có khối triggers. Polling được thêm bằng commit riêng sau khi pilot đạt.
pipeline {
  agent { label 'ci-linux' }

  options {
    skipDefaultCheckout()
    timeout(time: 60, unit: 'MINUTES')   // tạm, chốt sau khi đo cold build
    disableConcurrentBuilds()
    buildDiscarder(logRotator(numToKeepStr: '20', artifactNumToKeepStr: '5'))
  }

  environment {
    CI = 'true'
    TZ = 'Asia/Ho_Chi_Minh'   // chỉ cho tiến trình test
    CI_VENV = "${WORKSPACE}/.ci-venvs/base"
    CI_VENV_MMF = "${WORKSPACE}/.ci-venvs/mmf"
  }

  stages {
    stage('Lấy code') {
      steps {
        deleteDir()
        script {
          def scmInfo = checkout scm
          echo "repo=${scmInfo.GIT_URL} nhánh=${scmInfo.GIT_BRANCH} sha=${scmInfo.GIT_COMMIT}"
        }
        sh 'git rev-parse HEAD && /usr/bin/python3.14 --version && /usr/lib/postgresql/18/bin/postgres --version'
      }
    }
    stage('Môi trường') {
      // Pilot: venv mới mỗi build, không dùng cache của pip.
      steps {
        sh '''#!/bin/bash
set -euo pipefail
bash ci/ram.sh start
mkdir -p reports
for name in base mmf; do
  venv=.ci-venvs/$name
  requirements=requirements/ci.txt
  if [ "$name" = mmf ]; then requirements=requirements/ci-mmf.txt; fi
  /usr/bin/python3.14 -m venv "$venv"
  pip() { "$venv/bin/python" -m pip --disable-pip-version-check "$@"; }
  pip install --no-cache-dir --progress-bar off --index-url https://download.pytorch.org/whl/cpu -r requirements/ci-torch.txt
  pip install --no-cache-dir --progress-bar off -r "$requirements"
  pip install --no-deps -e .
  pip check
  pip list --format=freeze --exclude ai-core > "reports/freeze-$name.txt"
  "$venv/bin/python" -c 'import torch; assert torch.__version__.endswith("+cpu") and torch.version.cuda is None, torch.__version__; print("torch", torch.__version__)'
done
'''
      }
    }
    stage('Phân hoạch suite') {
      steps { sh 'bash ci/test.sh partition' }
    }
    stage('PostgreSQL') {
      steps { sh 'bash ci/test.sh pg' }
      post {
        // Thiếu báo cáo sau khi đã tới bước test thì build phải đỏ.
        always { junit testResults: 'reports/pg.xml', allowEmptyResults: false }
      }
    }
    stage('Test nền') {
      steps { sh 'bash ci/test.sh base' }
      post {
        always { junit testResults: 'reports/base.xml', allowEmptyResults: false }
      }
    }
    stage('Test mmf') {
      steps { sh 'bash ci/test.sh mmf' }
      post {
        always { junit testResults: 'reports/mmf.xml', allowEmptyResults: false }
      }
    }
  }

  post {
    always {
      sh 'if [ -f ci/ram.sh ]; then bash ci/ram.sh report; fi; du -sh .; df -h /'
    }
    success { archiveArtifacts artifacts: 'reports/freeze-*.txt' }
  }
}
