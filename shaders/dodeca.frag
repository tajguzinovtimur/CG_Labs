#version 450
layout(location=0) in vec3 worldPosition;
layout(location=1) in vec3 worldNormal;
layout(location=0) out vec4 outColor;
layout(set=0,binding=0,std140) uniform Scene {
 vec4 translation, rotation, scaling;
 vec4 cameraPosition, cameraRotation, projection;
 vec4 lightDirection, lightColor, ambient;
 vec4 albedo, specular;
} u;
vec3 safeNormalize(vec3 v){return v/max(length(v),0.000001);}
void main(){
 vec3 N=normalize(worldNormal);
 vec3 L=safeNormalize(-u.lightDirection.xyz);
 vec3 V=safeNormalize(u.cameraPosition.xyz-worldPosition);
 vec3 H=safeNormalize(L+V);
 float diffuse=max(dot(N,L),0.0);
 float spec=diffuse>0.0?pow(max(dot(N,H),0.0),u.specular.w):0.0;
 vec3 ambient=u.ambient.rgb*u.ambient.w*u.albedo.rgb;
 vec3 direct=u.lightColor.rgb*u.lightColor.w*(u.albedo.rgb*diffuse+u.specular.rgb*spec);
 outColor=vec4(ambient+direct,1.0);
}
