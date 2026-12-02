; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

define void @__pypto_vf__c2a_compress__2_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 1536
  %3 = getelementptr float, ptr addrspace(6) %0, i64 512
  %4 = getelementptr float, ptr addrspace(6) %0, i64 1024
  %5 = getelementptr float, ptr addrspace(6) %0, i64 3072
  br label %6

6:                                                ; preds = %aivscope.latch, %1
  %7 = phi i64 [ %54, %aivscope.latch ], [ 0, %1 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %55

9:                                                ; preds = %6
  %10 = getelementptr float, ptr addrspace(6) %2, i64 0
  %11 = getelementptr float, ptr addrspace(6) %3, i64 0
  %12 = getelementptr float, ptr addrspace(6) %4, i64 0
  %13 = getelementptr float, ptr addrspace(6) %0, i64 0
  %14 = getelementptr float, ptr addrspace(6) %5, i64 0
  %15 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %16 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %17

17:                                               ; preds = %25, %9
  %18 = phi i16 [ %52, %25 ], [ 0, %9 ]
  %19 = phi ptr addrspace(6) [ %28, %25 ], [ %10, %9 ]
  %20 = phi ptr addrspace(6) [ %31, %25 ], [ %11, %9 ]
  %21 = phi ptr addrspace(6) [ %34, %25 ], [ %12, %9 ]
  %22 = phi ptr addrspace(6) [ %37, %25 ], [ %13, %9 ]
  %23 = phi ptr addrspace(6) [ %51, %25 ], [ %14, %9 ]
  %24 = icmp slt i16 %18, 8
  br i1 %24, label %25, label %53

25:                                               ; preds = %17
  %26 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %19, i32 256, i32 0, i32 1)
  %27 = extractvalue { <64 x float>, ptr addrspace(6) } %26, 0
  %28 = extractvalue { <64 x float>, ptr addrspace(6) } %26, 1
  %29 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %20, i32 256, i32 0, i32 1)
  %30 = extractvalue { <64 x float>, ptr addrspace(6) } %29, 0
  %31 = extractvalue { <64 x float>, ptr addrspace(6) } %29, 1
  %32 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %21, i32 256, i32 0, i32 1)
  %33 = extractvalue { <64 x float>, ptr addrspace(6) } %32, 0
  %34 = extractvalue { <64 x float>, ptr addrspace(6) } %32, 1
  %35 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %22, i32 256, i32 0, i32 1)
  %36 = extractvalue { <64 x float>, ptr addrspace(6) } %35, 0
  %37 = extractvalue { <64 x float>, ptr addrspace(6) } %35, 1
  %38 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %27, <64 x float> %30, <256 x i1> %15)
  %39 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %27, <64 x float> %38, <256 x i1> %15)
  %40 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %30, <64 x float> %38, <256 x i1> %15)
  %41 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %39, <256 x i1> %15)
  %42 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %40, <256 x i1> %15)
  %43 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %41, <64 x float> %42, <256 x i1> %15)
  %44 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %41, <64 x float> %43, <256 x i1> %15)
  %45 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %42, <64 x float> %43, <256 x i1> %15)
  %46 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %33, <64 x float> %44, <256 x i1> %15)
  %47 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %36, <64 x float> %45, <256 x i1> %15)
  %48 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %46, <64 x float> %47, <256 x i1> %15)
  %49 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %48, <256 x i1> %15, i32 0, i32 0, i32 0)
  %50 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %49, <256 x i1> %16, i32 0)
  %51 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %50, ptr addrspace(6) %23, i32 256, i32 2, i32 1, <256 x i1> %15)
  %52 = add i16 %18, 1
  br label %17

53:                                               ; preds = %17
  call void @llvm.hivm.mem.bar.vst.vld()
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %53
  %54 = add i64 %7, 1
  br label %6, !llvm.loop !1

55:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
