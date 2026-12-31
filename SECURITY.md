# Security Policy

## Project status

This repository is an early research scaffold. It is not a production reconstruction service. The Flask upload interface is a local prototype and should not be exposed to untrusted networks.

## Supported versions

There are no stable releases. Security fixes, if any, are made on the default branch.

## Reporting a vulnerability

Please do not publish exploit details in a public issue. Use GitHub's private vulnerability reporting feature if it is enabled for this repository. Otherwise, contact the repository maintainer privately through GitHub.

Include the affected file, the commit or branch, reproduction steps and the potential impact.

## Current considerations

- The upload application accepts user-supplied files and does not currently implement authentication or a complete abuse-prevention system.
- Uploaded files are stored locally; deployment operators would need retention limits and cleanup.
- The training pipeline is incomplete, and the app should not be used as a public upload service.
- Do not upload private images or sensitive scene data to a public deployment.
