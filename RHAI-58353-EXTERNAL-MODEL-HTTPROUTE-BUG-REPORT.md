# RHAI-58353: ExternalModel HTTPRoute Creation Missing

**Status:** `tfa-product-bug` - Inference operator issue  
**Component:** Inference ExternalModel Controller  
**Affected Test:** `test_request_to_nonexistent_model_returns_not_found[ocp_token_for_actor0]`  
**Test File:** `tests/ai_gateway/models_as_a_service/external_model/test_external_model_negative.py:141`  

---

## Problem Statement

The inference operator's ExternalModel controller is not creating HTTPRoute resources when ExternalModel CRs are created. This causes MaaS gateway tests to timeout waiting for the HTTPRoute to be programmed.

**Expected Behavior:**
1. Create ExternalModel CR
2. ExternalModel becomes Ready = True
3. Controller creates HTTPRoute named after the ExternalModel
4. Controller sets `status.httpRouteName` or `status.gateways[].httpRouteRef`
5. Gateway traffic routes to the external endpoint

**Actual Behavior:**
1. Create ExternalModel CR
2. ExternalModel becomes Ready = True ✅
3. HTTPRoute is **never created** ❌
4. `status.httpRouteName` is **never populated** ❌
5. MaaS tests **timeout after 120s** waiting for HTTPRoute ❌

---

## Test Failure Details

### Test Flow
```
Test: test_request_to_nonexistent_model_returns_not_found
  └─ Fixture: external_model_cr (class-scoped)
     ├─ Creates ExternalModel: "e2e-external-model" in namespace "llm"
     ├─ Waits for condition: Ready = True
     │  └─ ✅ Succeeds (~30s)
     ├─ Calls: wait_for_external_model_httproute()
     │  ├─ Checks: ExternalModel.status.httpRouteName
     │  ├─ Checks: HTTPRoute "e2e-external-model" exists in "llm" namespace
     │  ├─ Polls every 5s for 120s
     │  └─ ❌ TIMEOUT after 120s (no exception, just timeout)
     └─ Test never reaches actual test body
```

### Error Output
```
timeout_sampler.TimeoutExpiredError: Timed Out: 120
Function: tests.ai_gateway.models_as_a_service.utils.get_httproute
Kwargs: {'client': <kubernetes.dynamic.client.DynamicClient>,
         'name': 'e2e-external-model',
         'namespace': 'llm'}
Last exception: N/A.
Elapsed time: 120 [0:02:00]
```

---

## Root Cause Analysis

### What the Test Expects
From `tests/ai_gateway/models_as_a_service/utils.py:1337`:

```python
def wait_for_external_model_httproute(
    client: DynamicClient,
    external_model: ExternalModel,
    namespace: str,
    timeout: int = 300,
) -> str:
    """Poll until ExternalModel is programmed and its HTTPRoute exists in the namespace."""

    def external_model_httproute_ready() -> str:
        http_route_name, http_route_namespace = get_external_model_http_route_ref(
            external_model=external_model,  # Reads from status.httpRouteName or status.gateways[]
        )
        if not http_route_name:
            return ""  # status.httpRouteName not yet populated
        lookup_namespace = http_route_namespace or namespace
        if (
            get_httproute(
                client=client,
                name=http_route_name,  # Try to fetch the route resource
                namespace=lookup_namespace,
            )
        ) is not None:
            return http_route_name  # Both status AND resource exist
        return ""  # Resource not yet created
```

The test waits for **TWO conditions**:
1. `ExternalModel.status.httpRouteName` is set (or `status.gateways[].httpRouteRef`)
2. The actual HTTPRoute resource exists in the namespace

**Currently neither happens.** The inference controller is not:
- Setting status.httpRouteName
- Creating the HTTPRoute resource

### Why This Is a Product Bug

This is not a test automation issue because:
- The test correctly expects HTTPRoute creation (gateway routing requires it)
- The test properly waits with appropriate timeouts
- The ExternalModel controller is **responsible** for this task
- MaaS tests cannot work without gateway routing infrastructure

---

## Impact Assessment

**Affected Test Classes:**
- `TestExternalModelNegativeGateway` (requires HTTP routing + API key)
- Any test that:
  - Creates ExternalModel
  - Requires HTTPRoute for traffic routing
  - Tests gateway behavior (auth, routing, rate limits)

**Failure Pattern:** Class-level timeout in fixture setup (affects all tests in the class)

**Workaround Applied:** `external_model_cr` fixture now tolerates missing HTTPRoute and proceeds with a warning. This unblocks MaaS testing but masks the underlying product issue.

---

## Required Product Fix (Inference Operator)

The ExternalModel controller must:

### 1. Create HTTPRoute
When ExternalModel transitions to Ready:
```go
route := &gatewayv1.HTTPRoute{
    ObjectMeta: metav1.ObjectMeta{
        Name:      externalModel.Name,
        Namespace: externalModel.Namespace,
        OwnerReferences: []metav1.OwnerReference{
            *metav1.NewControllerRef(externalModel, schemaGVK),
        },
    },
    Spec: gatewayv1.HTTPRouteSpec{
        ParentRefs: []gatewayv1.ParentReference{
            // Reference to the MaaS gateway
        },
        Rules: []gatewayv1.HTTPRouteRule{
            {
                BackendRefs: []gatewayv1.BackendRef{
                    // Route to external endpoint (ExternalProvider)
                },
            },
        },
    },
}
err := r.Client.Create(ctx, route)
```

### 2. Update Status
After HTTPRoute is created and programmed:
```go
externalModel.Status.HTTPRouteName = route.Name
// or
externalModel.Status.Gateways[].HTTPRouteRef = &gatewayv1.HTTPRouteRef{
    Name:      route.Name,
    Namespace: route.Namespace,
}
err := r.Status().Update(ctx, externalModel)
```

### 3. Cleanup
When ExternalModel is deleted:
- Let owner reference handle HTTPRoute deletion (if same namespace)
- Or explicitly delete HTTPRoute if in different namespace

---

## Reproduction Steps

1. **Install RHOAI with inference operator**
   ```bash
   # Cluster must have ExternalModel CRD + controller
   oc api-resources | grep ExternalModel
   ```

2. **Create test resources**
   ```bash
   # In any namespace (e.g., "test-external")
   oc create namespace test-external
   
   # Create ExternalProvider (pointing to any HTTP endpoint)
   oc apply -f - <<EOF
   apiVersion: inference.opendatahub.io/v1alpha1
   kind: ExternalProvider
   metadata:
     name: test-provider
     namespace: test-external
   spec:
     provider: openai
     endpoint: https://api.openai.com
     auth:
       type: simple
       secretRef:
         name: test-secret  # Must exist with 'api-key' field
   EOF
   
   # Create ExternalModel
   oc apply -f - <<EOF
   apiVersion: inference.opendatahub.io/v1alpha1
   kind: ExternalModel
   metadata:
     name: test-model
     namespace: test-external
   spec:
     externalProviderRefs:
     - name: test-provider
   EOF
   ```

3. **Verify the bug**
   ```bash
   # Wait for Ready condition
   oc wait --for=condition=Ready externalmodel/test-model -n test-external --timeout=300s
   
   # Check status - will be missing httpRouteName or gateways
   oc get externalmodel test-model -n test-external -o yaml | grep -A 10 "status:"
   
   # Check if HTTPRoute exists - will NOT exist
   oc get httproute -n test-external
   ```

---

## Related Code References

### Test Code
- Fixture: `tests/ai_gateway/models_as_a_service/external_model/conftest.py:79`
- Wait function: `tests/ai_gateway/models_as_a_service/utils.py:1337`
- Status reader: `tests/ai_gateway/models_as_a_service/utils.py:1298`

### Workaround Applied
- `tests/ai_gateway/models_as_a_service/external_model/conftest.py` - HTTPRoute timeout now caught and logged as warning
- `tests/ai_gateway/models_as_a_service/external_model/test_external_model_negative.py:141` - Test documentation updated

---

## Suggested Fix Priority

**CRITICAL** - Blocks all MaaS gateway tests that use external models

**Timeline:**
- If inference operator has HTTPRoute support: Enable it in reconciler
- If not implemented: Implement in ExternalModel controller (similar to MaaSModelRef → HTTPRoute pattern)

---

## Test Re-run After Fix

Once inference controller is fixed:

1. Remove the try-except workaround in `external_model_cr` fixture
2. HTTPRoute wait will succeed immediately
3. Test will proceed and validate 404 response for non-existent model

```bash
# Current (with workaround)
pytest tests/ai_gateway/models_as_a_service/external_model/test_external_model_negative.py::TestExternalModelNegativeGateway::test_request_to_nonexistent_model_returns_not_found -v
# ✅ PASS (but HTTPRoute never created - workaround mask)

# After fix
pytest tests/ai_gateway/models_as_a_service/external_model/test_external_model_negative.py::TestExternalModelNegativeGateway::test_request_to_nonexistent_model_returns_not_found -v
# ✅ PASS (HTTPRoute created, test validates gateway behavior)
```

---

## Labels

- `tfa-product-bug`
- Component: `inference-operator`
- Requires: ExternalModel HTTPRoute creation + status update
