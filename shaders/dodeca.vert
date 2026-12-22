#version 450
layout(location=0) in vec3 inPosition;
layout(location=1) in vec3 inNormal;
layout(location=2) in vec2 inUV;
layout(location=2) out vec2 uv;
layout(location=0) out vec3 worldPosition;
layout(location=1) out vec3 worldNormal;
layout(set=0,binding=0,std140) uniform Scene {
 vec4 translation, rotation, scaling;
 vec4 cameraPosition, cameraRotation, projection;
 vec4 lightDirection, lightColor, ambient;
 vec4 specular;
 mat4 lightVP;
} u;
mat3 rotationMatrix(vec3 a){
 float cx=cos(a.x),sx=sin(a.x),cy=cos(a.y),sy=sin(a.y),cz=cos(a.z),sz=sin(a.z);
 mat3 rx=mat3(1,0,0, 0,cx,sx, 0,-sx,cx);
 mat3 ry=mat3(cy,0,-sy, 0,1,0, sy,0,cy);
 mat3 rz=mat3(cz,sz,0, -sz,cz,0, 0,0,1);
 return rz*ry*rx;
}
void main(){
 uv=inUV;
 mat3 R=rotationMatrix(u.rotation.xyz);
 worldPosition=R*(inPosition*u.scaling.xyz)+u.translation.xyz;
 // Inverse transpose of the model's linear transform: R * inverse(S).
 worldNormal=normalize(R*(inNormal/u.scaling.xyz));
 vec3 p=transpose(rotationMatrix(u.cameraRotation.xyz))*(worldPosition-u.cameraPosition.xyz);
 float f=1.0/tan(u.projection.x*0.5);
 const float n=0.1, z=100.0;
 gl_Position=vec4(f*p.x/u.projection.y,-f*p.y,z/(n-z)*p.z+z*n/(n-z),-p.z);
}
