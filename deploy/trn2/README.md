# LingBot live demo on trn2 (cluster KEEP-ray)

Runs on one node, ip-192-168-120-137 (pinned in every yaml). Device claims: lbw-dit `xl-lnc2` (8 devices),
Muse-Glimmer on the sglang-neuron plugin `m-trn2` (2 devices), lbw-vae 2 x `s-lnc2-trn2` (1 device each).
The VLM is the plugin (muse-glimmer-30b-sglang.yaml); the vLLM one stays at 0 replicas.
mk.py writes lbw-dit, lbw-vae, lbw-web and the vLLM yaml; the plugin yaml is written by hand.

Start (DiT and Muse first, so the VAEs do not take the device pair Muse needs; about 10 min when the caches are warm):

    kubectl --context keep-ray apply -f deploy/trn2/lbw-dit.yaml -f deploy/trn2/muse-glimmer-30b-sglang.yaml
    kubectl --context keep-ray apply -f deploy/trn2/lbw-vae.yaml -f deploy/trn2/lbw-web.yaml

Check:

    kubectl --context keep-ray get pods -l owner=yahavb-mg-loop -o wide
    kubectl --context keep-ray logs deploy/muse-glimmer-30b-sglang -c sglang | grep PROVENANCE
    kubectl --context keep-ray logs deploy/lbw-dit --tail=20

Describe test (live session, then /api/describe, from inside lbw-web):

    kubectl --context keep-ray cp deploy/trn2/describe_test.py $(kubectl --context keep-ray get pod -l app=lbw-web -o name | cut -d/ -f2):/tmp/
    kubectl --context keep-ray exec deploy/lbw-web -- python /tmp/describe_test.py

Browser: the ALB of ingress.yaml, path /lbw/ (inbound only from your IP).

Stop (Services and the ingress stay):

    kubectl --context keep-ray scale deploy lbw-dit lbw-vae lbw-web muse-glimmer-30b-sglang --replicas=0
