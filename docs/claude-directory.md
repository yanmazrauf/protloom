# ProtLoom for the Claude Connectors Directory

Submit ProtLoom as an **MCP connector** with interactive UI in the
[Claude developer portal](https://claude.ai/directory/manage). A published directory
listing lets people find ProtLoom by name in Claude Desktop and add it from the catalog.

## Listing draft

| Field | Value |
| --- | --- |
| Product name | ProtLoom |
| Proposed slug | `protloom`, subject to availability |
| One-line description | Look up known protein functions and rank additional Gene Ontology terms using neighbor evidence and a ProtT5 classifier. |
| Server URL | https://rauf-yanmaz--protloom-mcp.us-east.modal.run/mcp |
| User documentation | https://rauf-yanmaz--protloom-mcp.us-east.modal.run/guide |
| Privacy notice | https://rauf-yanmaz--protloom-mcp.us-east.modal.run/privacy |
| Icon | `src/protloom/mcp/public/icon.png` |
| Authentication | No sign-in. The service reads public reference data and performs bounded research inference. |
| Support contact | Pending an owner-approved public support channel. |

**Detail card**

ProtLoom brings reviewed protein annotations and research predictions into Claude.
Search Swiss-Prot by protein name or UniProt accession. Open the interactive analysis
to inspect known Gene Ontology annotations with their evidence. Ask ProtLoom to rank
additional functions by neighbor support. In aspects without known terms, a neural
network refines the ranking.
Compare how the rankings change when you supply a GO term as a hypothesis. The result
distinguishes known annotations, model rankings and user assumptions. Predictions
use precomputed reference embeddings and share a global daily quota.

## Examples and carousel

| Screenshot | Example prompt |
| --- | --- |
| 01-known-annotations.png | Show the known Gene Ontology annotations and evidence for P60010 using ProtLoom. |
| 02-predicted-functions.png | Use ProtLoom to predict five cellular component terms for A0A0C5B5G6. |
| 03-compare-assumptions.png | Compare ProtLoom's cellular component predictions for A0A0C5B5G6 before and after assuming GO:0016020. Show five terms. |

Search example: “Find reviewed yeast actin proteins with ProtLoom and give me their
UniProt accessions.”

The carousel captures use the deployed app resource and real tool responses in the
local MCP AppBridge harness. Keep these captures with the review materials outside Git.

## Submission

Verify the owner contact and support channel, then add the public support contact
to the privacy notice. Confirm the submitting account is eligible and review the
publisher acknowledgments in the portal. Use the four examples above to verify the
tools in the intended Claude client. Use the live endpoint for reviewer access,
under the public reference-only and daily quota settings.

[Submission instructions](https://claude.com/docs/connectors/building/submission) ·
[Directory requirements](https://support.claude.com/en/articles/13145358-anthropic-software-directory-policy)
