#version 450
layout(location=0) in vec3 inPosition;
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
 vec3 world=rotationMatrix(u.rotation.xyz)*(inPosition*u.scaling.xyz)+u.translation.xyz;
 gl_Position=u.lightVP*vec4(world,1.0);
}
