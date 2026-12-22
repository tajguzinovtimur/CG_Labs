#version 450
layout(location=0) in vec3 worldPosition;
layout(location=1) in vec3 worldNormal;
layout(location=2) in vec2 uv;
layout(set=0,binding=1) uniform sampler2D albedoTexture;
layout(set=0,binding=2) uniform sampler2DShadow shadowMap;
layout(location=0) out vec4 outColor;
layout(set=0,binding=0,std140) uniform Scene {
 vec4 translation, rotation, scaling;
 vec4 cameraPosition, cameraRotation, projection;
 vec4 lightDirection, lightColor, ambient;
 vec4 specular;
 mat4 lightVP;
} u;
vec3 safeNormalize(vec3 v){return v/max(length(v),0.000001);}
void main(){
 vec3 albedo=texture(albedoTexture,uv).rgb;
 if(u.translation.w>0.5){vec2 tile=floor(uv*12.0);albedo=vec3(mix(0.35,0.65,mod(tile.x+tile.y,2.0)));}
 vec4 clip=u.lightVP*vec4(worldPosition,1.0);
 vec3 q=clip.xyz/clip.w;
 vec2 st=q.xy*0.5+0.5;
 float visibility=1.0;
 if(all(greaterThanEqual(st,vec2(0))) && all(lessThanEqual(st,vec2(1))) && q.z>=0.0 && q.z<=1.0)
  visibility=texture(shadowMap,vec3(st,q.z-0.00015));
 vec3 N=normalize(worldNormal);
 vec3 L=safeNormalize(-u.lightDirection.xyz);
 vec3 V=safeNormalize(u.cameraPosition.xyz-worldPosition);
 vec3 H=safeNormalize(L+V);
 float diffuse=max(dot(N,L),0.0);
 float spec=diffuse>0.0?pow(max(dot(N,H),0.0),u.specular.w):0.0;
 vec3 ambient=u.ambient.rgb*u.ambient.w*albedo;
 vec3 direct=u.lightColor.rgb*u.lightColor.w*(albedo*diffuse+u.specular.rgb*spec);
 outColor=vec4(ambient+visibility*direct,1.0);
}
